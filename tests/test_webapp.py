"""Tests for the visualization platform.

Weighted towards the things a judge will actually do to it. Software stability
is explicitly graded, and the failure that matters is not a wrong number, it is
an unhandled exception or a UI that sticks on "processing" forever. So every
case below asserts that the server answers with something a non-developer can
read, and that the job reaches a terminal state.

The real checkpoint is never loaded: a stand-in model keeps the suite fast and
offline, exactly as the Stage 1 pipeline tests do.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from tests.test_pipeline import StubDepthModel
from webapp.app import create_app
from webapp.jobs import JobStore
from webapp.runner import PipelineRunner

SIZE = 160


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """A platform client whose pipeline uses a stand-in depth model."""
    from stage1_depth.device import select_device
    from webapp import runner as runner_module

    device = select_device("cpu")

    def fake_get(self, config):  # noqa: ANN001, ANN202 - test double
        """Return a stub model instead of loading a checkpoint."""
        return StubDepthModel(config, device), device

    monkeypatch.setattr(runner_module.ModelCache, "get", fake_get)
    return TestClient(create_app(tmp_path / "work", dem_source=_StubDEM()))


class _StubDEM:
    """A synthetic DEM so the suite never reaches the SRTM tile server.

    Returns a smooth ramp over whatever bounds are asked for, which is enough
    for the calibration to fit something and for the plumbing to be exercised.
    """

    name = "stub DEM (test fixture)"

    def fetch(self, west: float, south: float, east: float,
              north: float) -> object:
        """Return a synthetic DEM covering the requested bounds."""
        from stage2_calibration.dem import DEMTile

        side = 64
        rows = np.linspace(2000.0, 1000.0, side, dtype=np.float32)[:, None]
        cols = np.linspace(0.0, 400.0, side, dtype=np.float32)[None, :]
        pad = 0.05
        return DEMTile(
            elevations=np.repeat(rows, side, axis=1) + np.repeat(cols, side, axis=0),
            west=west - pad, north=north + pad,
            pixel_degrees=((east - west) + 2 * pad) / side,
            source="stub DEM (test fixture)",
        )


def _png_bytes(width: int = SIZE, height: int = SIZE) -> bytes:
    """Return a small valid PNG."""
    rng = np.random.default_rng(0)
    buffer = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8),
                    "RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _reference_npy(width: int = SIZE, height: int = SIZE) -> bytes:
    """Return a .npy of plausible heights on the same grid."""
    buffer = io.BytesIO()
    rows = np.linspace(0, 20, height, dtype=np.float32)[:, None]
    np.save(buffer, np.repeat(rows, width, axis=1))
    return buffer.getvalue()


def _wait(client: TestClient, job_id: str, timeout: float = 60.0) -> dict:
    """Poll a job until it reaches a terminal state.

    Args:
        client: Test client.
        job_id: Job to await.
        timeout: Seconds before giving up.

    Returns:
        The terminal status document.

    Raises:
        AssertionError: If it never settles, which is itself the bug to catch.
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["state"] in ("done", "failed", "cancelled"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never finished: last state {body['state']}")


class TestHappyPath:
    """The flow the demo depends on."""

    def test_png_upload_produces_a_relative_scene(self, client: TestClient) -> None:
        """A plain PNG yields a navigable scene that is explicitly not metric."""
        response = client.post("/api/upload",
                               files={"image": ("tile.png", _png_bytes(), "image/png")})
        assert response.status_code == 200
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")

        result = job["result"]
        assert result["scene"]["units"] == "relative"
        assert result["input"]["is_georeferenced"] is False
        assert result["calibration"]["absolute_available"] is False
        assert "not metres" in result["calibration"]["reason"].lower()
        assert result["validation"] is None

    def test_scene_payload_is_served_to_the_viewer(self, client: TestClient) -> None:
        """The viewer must be able to fetch what the pipeline just produced."""
        response = client.post("/api/upload",
                               files={"image": ("tile.png", _png_bytes(), "image/png")})
        job = _wait(client, response.json()["id"])
        scene_id = job["result"]["scene_id"]

        meta = client.get(f"/viewer/scenes/{scene_id}/scene.json")
        assert meta.status_code == 200
        assert meta.json()["units"] == "relative"
        heights = client.get(f"/viewer/scenes/{scene_id}/height.bin")
        assert heights.status_code == 200
        assert len(heights.content) == SIZE * SIZE * 4
        assert client.get(f"/viewer/scenes/{scene_id}/texture.png").status_code == 200

    def test_reference_heights_unlock_metric_output_and_validation(
        self, client: TestClient
    ) -> None:
        """With control points the result is metric and scored."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png"),
            "reference": ("truth.npy", _reference_npy(), "application/octet-stream"),
        }, data={"anchor_count": "25"})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")

        result = job["result"]
        assert result["scene"]["units"] == "metres"
        assert result["calibration"]["path"] == "gcp"
        assert result["validation"]["overall"]["rmse"] is not None
        assert result["validation"]["overall"]["n_pixels"] > 0

    def test_control_points_are_excluded_from_the_score(
        self, client: TestClient
    ) -> None:
        """The web path must inherit the harness's anti-circularity guarantee."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png"),
            "reference": ("truth.npy", _reference_npy(), "application/octet-stream"),
        }, data={"anchor_count": "25"})
        job = _wait(client, response.json()["id"])
        removed = job["result"]["validation"]["masking"]["total_pixels_removed"]
        assert removed["fitting_points"] == 25

    def test_georeferenced_tiff_is_detected_and_explained(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A CRS is reported, and the SRTM gap is stated rather than hidden."""
        path = tmp_path / "geo.tif"
        rng = np.random.default_rng(1)
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE,
                           count=3, dtype="uint8", crs=CRS.from_epsg(32618),
                           transform=from_origin(300000, 4600000, 0.3, 0.3)) as ds:
            ds.write(rng.integers(0, 255, (3, SIZE, SIZE), dtype=np.uint8))

        response = client.post("/api/upload", files={
            "image": ("geo.tif", path.read_bytes(), "image/tiff")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")

        result = job["result"]
        assert result["input"]["is_georeferenced"] is True
        assert "32618" in result["input"]["crs"]
        # A georeferenced upload with no reference heights now takes the SRTM
        # path, which yields absolute elevation. The stub DEM makes this
        # deterministic and offline.
        assert result["scene"]["units"] == "metres"
        assert result["calibration"]["path"] == "srtm"
        assert result["calibration"]["accuracy_ceiling_m"] == 16.0
        assert "16 m" in result["calibration"]["ceiling_note"]

    def test_georeferenced_reports_its_own_pixel_size(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """GSD comes from the raster, not from a form field.

        The ISRO evaluation imagery will not share GAMUS's 0.33 m, so a
        hardcoded value would be wrong on exactly the imagery that matters.
        """
        path = tmp_path / "geo2.tif"
        rng = np.random.default_rng(7)
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE,
                           count=3, dtype="uint8", crs=CRS.from_epsg(32618),
                           transform=from_origin(300000, 4600000, 2.5, 2.5)) as ds:
            ds.write(rng.integers(0, 255, (3, SIZE, SIZE), dtype=np.uint8))
        response = client.post("/api/upload", files={
            "image": ("geo2.tif", path.read_bytes(), "image/tiff")})
        job = _wait(client, response.json()["id"])
        assert job["result"]["input"]["pixel_size_m"] == pytest.approx(2.5)


class TestStability:
    """The cases a judge will find by accident."""

    def test_wrong_file_type_is_refused_readably(self, client: TestClient) -> None:
        """A PDF must produce a sentence, not a stack trace."""
        response = client.post("/api/upload", files={
            "image": ("notes.pdf", b"%PDF-1.4 not an image", "application/pdf")})
        assert response.status_code == 400
        body = response.json()
        assert "not a supported image format" in body["error"]
        assert body["remedy"]
        assert "Traceback" not in str(body)

    def test_zero_byte_file_is_refused(self, client: TestClient) -> None:
        """An interrupted upload is named as such."""
        response = client.post("/api/upload",
                               files={"image": ("empty.png", b"", "image/png")})
        assert response.status_code == 400
        assert "empty" in response.json()["error"].lower()

    def test_corrupt_image_fails_with_the_pipelines_own_message(
        self, client: TestClient
    ) -> None:
        """Stage 1's typed error is surfaced, not replaced by a 500."""
        response = client.post("/api/upload", files={
            "image": ("broken.png", b"\x89PNG\r\n\x1a\n" + b"garbage" * 40, "image/png")})
        assert response.status_code == 200          # accepted, then fails in the job
        job = _wait(client, response.json()["id"])
        assert job["state"] == "failed"
        assert "broken.png" in job["error"]["error"]
        assert job["error"]["remedy"]

    def test_oversized_upload_is_refused_before_processing(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cap must reject early rather than after a long write."""
        from webapp import app as app_module

        monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1024)
        response = client.post("/api/upload", files={
            "image": ("huge.png", _png_bytes(400, 400), "image/png")})
        assert response.status_code == 413
        assert "upload limit" in response.json()["error"]

    def test_geotiff_with_no_crs_is_handled_as_relative(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A TIFF whose georeferencing is absent must not crash the branch."""
        path = tmp_path / "nocrs.tif"
        rng = np.random.default_rng(2)
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE,
                           count=3, dtype="uint8") as ds:
            ds.write(rng.integers(0, 255, (3, SIZE, SIZE), dtype=np.uint8))
        response = client.post("/api/upload", files={
            "image": ("nocrs.tif", path.read_bytes(), "image/tiff")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")
        assert job["result"]["input"]["is_georeferenced"] is False

    def test_truncated_geotiff_fails_cleanly(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A half-copied raster is a readable failure, not a 500."""
        path = tmp_path / "cut.tif"
        rng = np.random.default_rng(3)
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE,
                           count=3, dtype="uint8", crs=CRS.from_epsg(4326),
                           transform=from_origin(0, 0, 1, 1)) as ds:
            ds.write(rng.integers(0, 255, (3, SIZE, SIZE), dtype=np.uint8))
        data = path.read_bytes()
        response = client.post("/api/upload", files={
            "image": ("cut.tif", data[: len(data) // 3], "image/tiff")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "failed"
        assert job["error"]["error"]
        assert "traceback" not in job["error"] or job["error"].get("remedy")

    def test_mismatched_reference_grid_is_explained(self, client: TestClient) -> None:
        """Comparing different places is refused with the reason."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(SIZE, SIZE), "image/png"),
            "reference": ("truth.npy", _reference_npy(32, 32), "application/octet-stream"),
        })
        job = _wait(client, response.json()["id"])
        assert job["state"] == "failed"
        assert "same pixel grid" in job["error"]["remedy"]

    def test_second_upload_queues_behind_the_first(self, client: TestClient) -> None:
        """Two uploads must both complete, not compete for the GPU."""
        first = client.post("/api/upload", files={
            "image": ("a.png", _png_bytes(), "image/png")}).json()
        second = client.post("/api/upload", files={
            "image": ("b.png", _png_bytes(), "image/png")}).json()
        assert first["id"] != second["id"]
        for job_id in (first["id"], second["id"]):
            assert _wait(client, job_id)["state"] == "done"

    def test_unknown_job_id_is_a_clean_404(self, client: TestClient) -> None:
        """A stale browser tab must not produce a server error."""
        response = client.get("/api/jobs/doesnotexist")
        assert response.status_code == 404
        assert "No job called" in response.json()["error"]

    def test_cancelling_reaches_a_terminal_state(self, client: TestClient) -> None:
        """Navigating away must never leave a job stuck mid-flight."""
        created = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png")}).json()
        client.post(f"/api/jobs/{created['id']}/cancel")
        assert _wait(client, created["id"])["state"] in ("cancelled", "done")

    def test_cancelling_an_unknown_job_is_a_clean_404(self, client: TestClient) -> None:
        """Cancel on a stale id must not raise."""
        assert client.post("/api/jobs/nope/cancel").status_code == 404

    def test_no_file_selected_is_refused(self, client: TestClient) -> None:
        """An empty filename is a user mistake, reported as one."""
        response = client.post("/api/upload", files={
            "image": ("", b"", "application/octet-stream")})
        assert response.status_code in (400, 422)

    def test_unknown_model_size_is_refused(self, client: TestClient) -> None:
        """A tampered form value must not reach the model loader."""
        response = client.post("/api/upload",
                               files={"image": ("tile.png", _png_bytes(), "image/png")},
                               data={"model_size": "enormous"})
        assert response.status_code == 400
        assert "Unknown model size" in response.json()["error"]


class TestDsmDownload:
    """The deliverable: a DSM the user can take away in a standard format.

    "Accepts single-view optical satellite imagery … and outputs a
    high-fidelity DSM in a standard geospatial format" is the requirement, and
    a scene that exists only inside the browser does not meet it. These check
    the file, not the button: what it contains, what it claims, and what it
    deliberately does not claim.
    """

    def test_relative_scene_downloads_as_a_tiff_that_claims_no_crs(
        self, client: TestClient
    ) -> None:
        """A PNG upload yields a readable raster with no coordinate system."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")

        download = job["result"]["download"]
        assert download["georeferenced"] is False
        assert download["units"] == "relative (unitless)"
        # The units have to survive leaving the browser: a float32 raster of
        # metres and one of unitless depth are indistinguishable by inspection.
        assert "relative_unitless" in download["filename"]

        got = client.get(download["url"])
        assert got.status_code == 200
        assert got.headers["content-type"] == "image/tiff"
        assert download["filename"] in got.headers["content-disposition"]

        with rasterio.open(io.BytesIO(got.content)) as raster:
            assert raster.crs is None, "no CRS may be invented for a PNG"
            assert raster.count == 1 and raster.dtypes == ("float32",)
            assert raster.width == SIZE and raster.height == SIZE
            tags = raster.tags()
            assert "UNITLESS" in tags["CAVEAT"].upper()
            assert "no coordinate system has been assumed" in (
                tags["GEOREFERENCING"].lower())
            # North-up pixel grid: the identity transform renders mirrored.
            assert raster.bounds.top > raster.bounds.bottom

    def test_georeferenced_scene_keeps_its_crs_and_transform(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A GeoTIFF upload comes back out on the same ground it went in on."""
        path = tmp_path / "geo.tif"
        rng = np.random.default_rng(7)
        transform = from_origin(300000, 4600000, 0.3, 0.3)
        with rasterio.open(path, "w", driver="GTiff", height=SIZE, width=SIZE,
                           count=3, dtype="uint8", crs=CRS.from_epsg(32618),
                           transform=transform) as dataset:
            dataset.write(rng.integers(0, 255, (3, SIZE, SIZE), dtype=np.uint8))

        response = client.post("/api/upload", files={
            "image": ("geo.tif", path.read_bytes(), "image/tiff")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done", job.get("error")

        download = job["result"]["download"]
        assert download["georeferenced"] is True
        assert download["units"] == "metres"

        got = client.get(download["url"])
        assert got.status_code == 200
        with rasterio.open(io.BytesIO(got.content)) as raster:
            assert raster.crs == CRS.from_epsg(32618)
            # Exactly the source transform: a DSM one pixel off its imagery is
            # worse than one with no georeferencing at all.
            assert raster.transform.almost_equals(transform)
            assert raster.dtypes == ("float32",)
            assert np.isnan(raster.nodata)
            scene = client.get(f"/viewer/scenes/{job['id']}/scene.json").json()
            assert raster.read(1).shape == (scene["height"], scene["width"])

    def test_downloaded_heights_are_the_ones_on_screen(
        self, client: TestClient
    ) -> None:
        """The file and the rendered surface come from one array, not two."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png")})
        job = _wait(client, response.json()["id"])
        scene = client.get(f"/viewer/scenes/{job['id']}/scene.json").json()
        payload = client.get(f"/viewer/scenes/{job['id']}/{scene['height_file']}").content
        drawn = np.frombuffer(payload, dtype="<f4").reshape(
            scene["height"], scene["width"])

        with rasterio.open(io.BytesIO(client.get(
                job["result"]["download"]["url"]).content)) as raster:
            assert np.array_equal(raster.read(1), drawn, equal_nan=True)

    def test_unknown_scene_is_a_readable_404(self, client: TestClient) -> None:
        """A stale link explains itself instead of returning a stack trace."""
        response = client.get("/api/scenes/nosuchscene/dsm.tif")
        assert response.status_code == 404
        assert "nosuchscene" in response.json()["error"]
        assert response.json()["remedy"]

    def test_scene_id_cannot_escape_the_scenes_directory(
        self, client: TestClient
    ) -> None:
        """The scene name reaches the filesystem, so it is constrained."""
        for attempt in ("..", "../uploads", "%2e%2e%2f", "a/b"):
            response = client.get(f"/api/scenes/{attempt}/dsm.tif")
            assert response.status_code in (400, 404), attempt
            assert "tif" not in response.headers.get("content-type", "")


class TestProjectedOutput:
    """Things that are wrong only because they end up on a projector."""

    def test_error_messages_name_the_file_not_the_server_path(
        self, client: TestClient, tmp_path: Path
    ) -> None:
        """A failure quotes the filename alone, never the upload directory.

        The pipeline's own message embeds the path it was handed, which is a
        server-side temporary directory nobody in the room can act on.
        """
        response = client.post("/api/upload", files={
            "image": ("broken.png", b"\x89PNG\r\n\x1a\n" + b"garbage" * 40,
                      "image/png")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "failed"
        blob = " ".join(str(v) for v in job["error"].values())
        assert "broken.png" in blob
        assert str(tmp_path) not in blob
        assert "uploads/" not in blob

    def test_redaction_leaves_ordinary_prose_alone(self) -> None:
        """Only real server paths are shortened, not every slash in sight."""
        from webapp.errors import path_redactor

        redact = path_redactor("/srv/demo/work")
        assert redact("Upload a PNG/JPEG; see RMSE/MAE.") == (
            "Upload a PNG/JPEG; see RMSE/MAE.")
        assert redact("/srv/demo/work/uploads/ab12/scene.tif is empty") == (
            "scene.tif is empty")

    def test_generated_scenes_are_distinguishable_from_curated_ones(
        self, client: TestClient
    ) -> None:
        """The viewer index says which scenes an upload produced.

        The demo gallery is curated; without this flag every rehearsal run
        appends to it and there is no way to tell the prepared scenes from the
        session's leftovers.
        """
        response = client.post("/api/upload", files={
            "image": ("live.png", _png_bytes(), "image/png")})
        job = _wait(client, response.json()["id"])
        assert job["state"] == "done"
        index = client.get("/viewer/scenes/index.json").json()
        entry = next(e for e in index["scenes"] if e["dir"] == job["id"])
        assert entry["curated"] is False


class TestUploadValidation:
    """Direct checks on the pre-flight validator."""

    def test_suffix_check_rejects_unsupported(self, tmp_path: Path) -> None:
        """The message names the formats the problem statement allows."""
        path = tmp_path / "x.bmp"
        path.write_bytes(b"xx")
        with pytest.raises(Exception) as excinfo:
            PipelineRunner.validate_upload(path, "x.bmp")
        assert "not a supported image format" in str(excinfo.value)
        assert "GeoTIFF" in (excinfo.value.remedy or "")

    def test_accepts_every_documented_format(self, tmp_path: Path) -> None:
        """PNG, JPEG and TIFF must all pass pre-flight."""
        for name in ("a.png", "b.jpg", "c.jpeg", "d.tif", "e.tiff"):
            path = tmp_path / name
            path.write_bytes(b"data")
            PipelineRunner.validate_upload(path, name)


class TestJobStore:
    """Queue bookkeeping."""

    def test_queue_position_counts_only_waiting_jobs(self) -> None:
        """The number shown to a waiting user must mean what it says."""
        store = JobStore()
        first = store.create("a.png")
        second = store.create("b.png")
        assert store.queue_position(first.id) == 0
        assert store.queue_position(second.id) == 1

    def test_finished_jobs_have_no_queue_position(self) -> None:
        """A completed job is not waiting for anything."""
        from webapp.jobs import JobState

        store = JobStore()
        job = store.create("a.png")
        store.update(job.id, state=JobState.DONE)
        assert store.queue_position(job.id) is None

    def test_old_finished_jobs_are_evicted(self) -> None:
        """The store must not grow without bound during a long demo."""
        from webapp.jobs import JobState

        store = JobStore(limit=3)
        for index in range(6):
            job = store.create(f"{index}.png")
            store.update(job.id, state=JobState.DONE)
        assert len(store.recent(50)) <= 3


class TestCorrelationReporting:
    """Correlation must survive the constant-fallback case.

    Caught by screenshotting, not by a test: when the inverted-fit guard
    replaces the transform with a constant, the calibrated prediction has zero
    variance and its correlation is undefined. That is precisely the situation
    where a low-correlation warning is supposed to fire, so reporting the
    prediction's correlation made the warning dead code on the tiles it
    targeted. It is taken from the Stage 1 depth map instead.
    """

    def _upload(self, client: TestClient, reference: bytes) -> dict:
        """Upload a fixed image with the given reference heights."""
        response = client.post("/api/upload", files={
            "image": ("tile.png", _png_bytes(), "image/png"),
            "reference": ("truth.npy", reference, "application/octet-stream"),
        })
        return _wait(client, response.json()["id"])

    def test_stage1_correlation_is_reported(self, client: TestClient) -> None:
        """A normal run carries the Stage 1 figure alongside the metrics."""
        job = self._upload(client, _reference_npy())
        assert job["state"] == "done", job.get("error")
        validation = job["result"]["validation"]
        assert "stage1_correlation" in validation
        assert validation["stage1_correlation"] is not None
        assert -1.0 <= validation["stage1_correlation"] <= 1.0

    def test_correlation_survives_a_constant_fallback(
        self, client: TestClient
    ) -> None:
        """An anti-correlated reference trips the guard; correlation must remain.

        The stand-in depth model rises with position, so a reference that falls
        with position forces a negative fit, which the guard rejects in favour
        of a constant.
        """
        buffer = io.BytesIO()
        rows = np.linspace(40, 0, SIZE, dtype=np.float32)[:, None]
        np.save(buffer, np.repeat(rows, SIZE, axis=1))
        job = self._upload(client, buffer.getvalue())
        assert job["state"] == "done", job.get("error")

        result = job["result"]
        validation = result["validation"]
        if result["calibration"].get("fallback_reason"):
            assert validation["prediction_is_constant"] is True
            assert validation["overall"]["correlation"] is None, (
                "a constant prediction cannot have a correlation")
        # Either way the Stage 1 figure must be available.
        assert validation["stage1_correlation"] is not None

    def test_truth_std_reaches_the_ui_payload(self, client: TestClient) -> None:
        """Scene relief is what lets a hard scene be told from a bad fit."""
        job = self._upload(client, _reference_npy())
        overall = job["result"]["validation"]["overall"]
        assert overall["truth_std"] is not None
        assert overall["truth_std"] > 0
        # A constant predictor would score exactly this, which is the claim the
        # UI makes in words.
        assert overall["rmse"] <= overall["truth_std"] * 1.5
