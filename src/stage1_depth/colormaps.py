"""Colormaps for the preview PNG, with no plotting dependency.

The two 256-entry lookup tables below are the exact ``matplotlib`` 3.11.2
``viridis`` and ``turbo`` colormaps, sampled at 256 points and stored as
hex-encoded RGB triplets. They are embedded rather than imported so that a
teammate or a judge can run Stage 1 with only the six declared dependencies
installed — a colour ramp is not a good reason to pull in a plotting stack.

Both ramps are perceptually ordered: ``viridis`` is additionally
colourblind-safe and monotonic in luminance, which is why it is the default.
``turbo`` has more apparent contrast and is offered for visually inspecting
fine structure, at the cost of being harder to read quantitatively.
"""

from __future__ import annotations

import numpy as np

__all__ = ["COLORMAPS", "apply_colormap", "normalize_for_display"]


def _decode(*chunks: str) -> np.ndarray:
    """Decode hex-encoded RGB triplets into a ``(256, 3)`` uint8 lookup table.

    Args:
        *chunks: Hex strings which, concatenated, encode 256 RGB triplets.

    Returns:
        The lookup table as a ``uint8`` array of shape ``(256, 3)``.
    """
    return np.frombuffer(bytes.fromhex("".join(chunks)), dtype=np.uint8).reshape(256, 3)


_VIRIDIS = _decode(
    "44015444025645045745055946075a46085c460a5d460b5e470d60470e61471063471164471365481467481668481769",
    "48186a481a6c481b6d481c6e481d6f481f70482071482173482374482475482576482677482878482979472a7a472c7a",
    "472d7b472e7c472f7d46307e46327e46337f463480453581453781453882443983443a83443b84433d84433e85423f85",
    "4240864241864142874144874045884046883f47883f48893e49893e4a893e4c8a3d4d8a3d4e8a3c4f8a3c508b3b518b",
    "3b528b3a538b3a548c39558c39568c38588c38598c375a8c375b8d365c8d365d8d355e8d355f8d34608d34618d33628d",
    "33638d32648e32658e31668e31678e31688e30698e306a8e2f6b8e2f6c8e2e6d8e2e6e8e2e6f8e2d708e2d718e2c718e",
    "2c728e2c738e2b748e2b758e2a768e2a778e2a788e29798e297a8e297b8e287c8e287d8e277e8e277f8e27808e26818e",
    "26828e26828e25838e25848e25858e24868e24878e23888e23898e238a8d228b8d228c8d228d8d218e8d218f8d21908d",
    "21918c20928c20928c20938c1f948c1f958b1f968b1f978b1f988b1f998a1f9a8a1e9b8a1e9c891e9d891f9e891f9f88",
    "1fa0881fa1881fa1871fa28720a38620a48621a58521a68522a78522a88423a98324aa8325ab8225ac8226ad8127ad81",
    "28ae8029af7f2ab07f2cb17e2db27d2eb37c2fb47c31b57b32b67a34b67935b77937b87838b9773aba763bbb753dbc74",
    "3fbc7340bd7242be7144bf7046c06f48c16e4ac16d4cc26c4ec36b50c46a52c56954c56856c66758c7655ac8645cc863",
    "5ec96260ca6063cb5f65cb5e67cc5c69cd5b6ccd5a6ece5870cf5773d05675d05477d1537ad1517cd2507fd34e81d34d",
    "84d44b86d54989d5488bd6468ed64590d74393d74195d84098d83e9bd93c9dd93ba0da39a2da37a5db36a8db34aadc32",
    "addc30b0dd2fb2dd2db5de2bb8de29bade28bddf26c0df25c2df23c5e021c8e020cae11fcde11dd0e11cd2e21bd5e21a",
    "d8e219dae319dde318dfe318e2e418e5e419e7e419eae51aece51befe51cf1e51df4e61ef6e620f8e621fbe723fde725",
)

_TURBO = _decode(
    "30123b32154333184a341b51351e5836215f37246638276d392a733a2d793b2f803c32863d358b3e38913f3b973f3e9c",
    "4040a24143a74146ac4249b1424bb5434eba4451bf4454c34456c74559cb455ccf455ed34661d64664da4666dd4669e0",
    "466be3476ee64771e94773eb4776ee4778f0477bf2467df44680f64682f84685fa4687fb458afc458cfd448ffe4391fe",
    "4294ff4196ff4099ff3e9bfe3d9efe3ba0fd3aa3fc38a5fb37a8fa35abf833adf731aff52fb2f42eb4f22cb7f02ab9ee",
    "28bceb27bee925c0e723c3e422c5e220c7df1fc9dd1ecbda1ccdd81bd0d51ad2d21ad4d019d5cd18d7ca18d9c818dbc5",
    "18ddc218dec018e0bd19e2bb19e3b91ae4b61ce6b41de7b21fe9af20eaac22ebaa25eca727eea42aefa12cf09e2ff19b",
    "32f29835f39438f4913cf58e3ff68a43f78746f8844af8804ef97d52fa7a55fa7659fb735dfc6f61fc6c65fd6969fd66",
    "6dfe6271fe5f75fe5c79fe597dff5680ff5384ff5188ff4e8bff4b8fff4992ff4796fe4499fe429cfe409ffd3fa1fd3d",
    "a4fc3ca7fc3aa9fb39acfb38affa37b1f936b4f836b7f735b9f635bcf534bef434c1f334c3f134c6f034c8ef34cbed34",
    "cdec34d0ea34d2e935d4e735d7e535d9e436dbe236dde037dfdf37e1dd37e3db38e5d938e7d739e9d539ebd339ecd13a",
    "eecf3aefcd3af1cb3af2c93af4c73af5c53af6c33af7c13af8be39f9bc39faba39fbb838fbb637fcb336fcb136fdae35",
    "fdac34fea933fea732fea431fea130fe9e2ffe9b2dfe992cfe962bfe932afe9029fd8d27fd8a26fc8725fc8423fb8122",
    "fb7e21fa7b1ff9781ef9751df8721cf76f1af66c19f56918f46617f36315f26014f15d13f05b12ef5811ed5510ec530f",
    "eb500eea4e0de84b0ce7490ce5470be4450ae2430ae14109df3f08dd3d08dc3b07da3907d83706d63506d43305d23105",
    "d02f05ce2d04cc2b04ca2a04c82803c52603c32503c12302be2102bc2002b91e02b71d02b41b01b21a01af1801ac1701",
    "a91601a71401a41301a112019e10019b0f01980e01950d01920b018e0a018b09028808028507028106027e05027a0403",
)

#: Available colormaps by name, each a ``(256, 3)`` uint8 lookup table.
COLORMAPS: dict[str, np.ndarray] = {"viridis": _VIRIDIS, "turbo": _TURBO}


def normalize_for_display(
    depth: np.ndarray, valid_mask: np.ndarray | None = None
) -> tuple[np.ndarray, float, float]:
    """Scale a relative depth map into ``[0, 1]`` for previewing.

    IMPORTANT — this normalisation is **per-image and is not comparable across
    images**. Depth Anything V2 emits relative depth with an arbitrary scale and
    shift that differ from one input to the next, and this function then
    stretches whatever range a given image happened to produce across the full
    colour ramp. Two previews that look identically bright therefore say nothing
    about the two scenes having similar elevation, and a preview says nothing at
    all about metres. Only the ``.npy``/GeoTIFF arrays carry the values Stage 2
    calibrates; the PNG is a human sanity check, never an input to anything.

    Args:
        depth: Relative depth, any shape.
        valid_mask: Optional boolean mask of real-data pixels. Invalid pixels
            are excluded from the range computation so a nodata border cannot
            dominate the stretch.

    Returns:
        Tuple of the normalised float32 array, plus the ``min`` and ``max``
        actually used, which the metadata sidecar records so the mapping from
        preview colour back to stored value is recoverable.
    """
    finite = np.isfinite(depth)
    if valid_mask is not None:
        finite &= valid_mask
    if not finite.any():
        return np.zeros(depth.shape, dtype=np.float32), 0.0, 0.0

    low = float(depth[finite].min())
    high = float(depth[finite].max())
    if high <= low:
        return np.zeros(depth.shape, dtype=np.float32), low, high

    scaled = (depth.astype(np.float32) - low) / (high - low)
    return np.clip(scaled, 0.0, 1.0, out=scaled), low, high


def apply_colormap(normalized: np.ndarray, name: str = "viridis") -> np.ndarray:
    """Map a ``[0, 1]`` array through a colormap lookup table.

    Args:
        normalized: Float array in ``[0, 1]``, typically from
            :func:`normalize_for_display`.
        name: ``"viridis"`` or ``"turbo"``.

    Returns:
        A ``uint8`` RGB array of shape ``(..., 3)``.

    Raises:
        KeyError: If ``name`` is not a known colormap.
    """
    if name not in COLORMAPS:
        raise KeyError(
            f"Unknown colormap {name!r}; available: {', '.join(sorted(COLORMAPS))}."
        )
    table = COLORMAPS[name]
    indices = np.clip(
        np.nan_to_num(normalized, nan=0.0) * 255.0, 0, 255
    ).astype(np.uint8)
    return table[indices]
