/**
 * Where the sun is, and what the viewer is allowed to say about it.
 *
 * Pure: no Three.js, no DOM, so it can be unit-tested against the positions
 * `astral` already computed for the scenes on disk.
 *
 * **Why a second implementation of solar geometry.** The project computes sun
 * position with `astral` in `src/webapp/sun.py`, but that runs when a scene is
 * built, not while someone drags a slider. Rather than trust a new algorithm,
 * the tests check this one against the azimuth and elevation `astral` recorded
 * in each georeferenced scene's `lighting` block: same place, same instant,
 * same answer to a fraction of a degree, or the tests fail.
 *
 * **What the viewer may say.** A clock time means nothing without a place and
 * a date, so a scene that carries no coordinates gets azimuth and elevation
 * only, described as illustrative, with no time and no date anywhere --
 * including in a recorded caption. A scene that does carry coordinates gets
 * **local solar time**, derived from its longitude: that is a real quantity
 * computable from the scene itself, where a civil timezone would be a guess
 * about jurisdictions and daylight saving that nothing in the scene records.
 *
 * None of this makes a surface more accurate. Lighting is cosmetic, and the
 * scene's own `lighting.note` says so; this module quotes that note rather
 * than writing its own version of it.
 */

/** Below this elevation the terrain is lit from so near the horizon that the
 *  shadow map degenerates, so the usable day stops here rather than at 0. */
export const MIN_SUN_ELEVATION_DEG = 0.5;

/** Minutes between samples when scanning a day for its daylight window. */
const SCAN_STEP_MINUTES = 2;

/** Minutes in a day. */
const DAY_MINUTES = 1440;

const DEG = Math.PI / 180;

/**
 * The sun's position at an instant, by the NOAA solar position algorithm.
 *
 * @param {number} latitude Degrees north.
 * @param {number} longitude Degrees east.
 * @param {Date} when The instant, in UTC.
 * @returns {{azimuthDeg: number, elevationDeg: number}} Azimuth clockwise from
 *   north, elevation above the horizon. Elevation may be negative.
 */
export function solarPosition(latitude, longitude, when) {
  // Julian day, then the century count the NOAA polynomials are written in.
  const julian = when.getTime() / 86400000 + 2440587.5;
  const t = (julian - 2451545) / 36525;

  const meanLongitude = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360;
  const meanAnomaly = 357.52911 + t * (35999.05029 - 0.0001537 * t);
  const eccentricity = 0.016708634 - t * (0.000042037 + 0.0000001267 * t);
  const centre = Math.sin(meanAnomaly * DEG) * (1.914602 - t * (0.004817 + 0.000014 * t))
    + Math.sin(2 * meanAnomaly * DEG) * (0.019993 - 0.000101 * t)
    + Math.sin(3 * meanAnomaly * DEG) * 0.000289;
  const trueLongitude = meanLongitude + centre;
  const omega = 125.04 - 1934.136 * t;
  const apparentLongitude = trueLongitude - 0.00569 - 0.00478 * Math.sin(omega * DEG);

  const meanObliquity = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813)))
    / 60) / 60;
  const obliquity = meanObliquity + 0.00256 * Math.cos(omega * DEG);

  const declination = Math.asin(
    Math.sin(obliquity * DEG) * Math.sin(apparentLongitude * DEG)) / DEG;

  // Equation of time, in minutes: the difference between apparent and mean
  // solar time. Leaving it out is the classic way to be a quarter of an hour
  // wrong in November.
  const y = Math.tan((obliquity / 2) * DEG) ** 2;
  const equationOfTime = 4 * (
    y * Math.sin(2 * meanLongitude * DEG)
    - 2 * eccentricity * Math.sin(meanAnomaly * DEG)
    + 4 * eccentricity * y * Math.sin(meanAnomaly * DEG) * Math.cos(2 * meanLongitude * DEG)
    - 0.5 * y * y * Math.sin(4 * meanLongitude * DEG)
    - 1.25 * eccentricity * eccentricity * Math.sin(2 * meanAnomaly * DEG)
  ) / DEG;

  const utcMinutes = (when.getTime() / 60000) % DAY_MINUTES;
  const trueSolarTime = (utcMinutes + equationOfTime + 4 * longitude + DAY_MINUTES * 2)
    % DAY_MINUTES;
  const hourAngle = trueSolarTime / 4 < 0
    ? trueSolarTime / 4 + 180 : trueSolarTime / 4 - 180;

  const lat = latitude * DEG;
  const dec = declination * DEG;
  const ha = hourAngle * DEG;
  const cosZenith = Math.sin(lat) * Math.sin(dec)
    + Math.cos(lat) * Math.cos(dec) * Math.cos(ha);
  const zenith = Math.acos(Math.min(1, Math.max(-1, cosZenith)));
  const elevationDeg = 90 - zenith / DEG;

  let azimuthDeg;
  const denominator = Math.cos(lat) * Math.sin(zenith);
  if (Math.abs(denominator) > 1e-9) {
    const cosAz = Math.min(1, Math.max(-1,
      (Math.sin(lat) * Math.cos(zenith) - Math.sin(dec)) / denominator));
    // acos gives the angle from north on one side only; the hour angle says
    // which side of the meridian the sun is on. Getting this branch the wrong
    // way round mirrors every azimuth about north -- a morning sun in the west
    // -- which the test against astral's recorded positions catches.
    const arc = Math.acos(cosAz) / DEG;
    azimuthDeg = hourAngle > 0 ? (arc + 180) % 360 : (540 - arc) % 360;
  } else {
    // Sun at the zenith or an observer at a pole: azimuth is undefined, so
    // report something stable rather than a NaN that would reach the shader.
    azimuthDeg = latitude > 0 ? 180 : 0;
  }
  return { azimuthDeg, elevationDeg };
}

/**
 * Convert local solar time to the UTC instant it names.
 *
 * Local solar time is mean solar time at the scene's own longitude: noon is
 * when the mean sun crosses that meridian. It needs no timezone database and
 * no assumption about daylight saving, both of which a scene file does not
 * record.
 *
 * @param {string} dateISO Calendar date, `YYYY-MM-DD`, in local solar time.
 * @param {number} minutes Minutes after local solar midnight.
 * @param {number} longitude Degrees east.
 * @returns {Date} The corresponding UTC instant.
 */
export function solarTimeToUTC(dateISO, minutes, longitude) {
  const [year, month, day] = dateISO.split('-').map(Number);
  const midnightUTC = Date.UTC(year, month - 1, day);
  return new Date(midnightUTC + (minutes - longitude * 4) * 60000);
}

/**
 * Local solar time, in minutes after midnight, for a UTC instant.
 *
 * @param {Date} when The instant.
 * @param {number} longitude Degrees east.
 * @returns {{dateISO: string, minutes: number}} The local solar date and time.
 */
export function utcToSolarTime(when, longitude) {
  const shifted = new Date(when.getTime() + longitude * 4 * 60000);
  const dateISO = shifted.toISOString().slice(0, 10);
  // Milliseconds included: the longitude offset is four minutes per degree,
  // which is rarely a whole second, and dropping the remainder made the round
  // trip lose up to a second every time.
  const minutes = shifted.getUTCHours() * 60 + shifted.getUTCMinutes()
    + shifted.getUTCSeconds() / 60 + shifted.getUTCMilliseconds() / 60000;
  return { dateISO, minutes };
}

/**
 * The part of a day during which the sun is usefully above the horizon.
 *
 * Scanned rather than solved: the closed forms for sunrise need their own
 * special cases at high latitude, and a scan states polar day and polar night
 * in the same terms as an ordinary day.
 *
 * @param {number} latitude Degrees north.
 * @param {number} longitude Degrees east.
 * @param {string} dateISO Calendar date in local solar time.
 * @returns {{kind: string, startMinutes: number, endMinutes: number,
 *            maxElevationDeg: number}} `kind` is `day`, `polar-day` or
 *   `polar-night`; the window is empty for polar night.
 */
export function daylightWindow(latitude, longitude, dateISO) {
  let first = null;
  let last = null;
  let maxElevationDeg = -90;
  for (let m = 0; m <= DAY_MINUTES; m += SCAN_STEP_MINUTES) {
    const { elevationDeg } = solarPosition(
      latitude, longitude, solarTimeToUTC(dateISO, m, longitude));
    if (elevationDeg > maxElevationDeg) maxElevationDeg = elevationDeg;
    if (elevationDeg >= MIN_SUN_ELEVATION_DEG) {
      if (first === null) first = m;
      last = m;
    }
  }
  if (first === null) {
    return { kind: 'polar-night', startMinutes: 0, endMinutes: 0, maxElevationDeg };
  }
  // Above the horizon at both ends of the scan: the sun never sets here today.
  const polar = first === 0 && last === DAY_MINUTES;
  return {
    kind: polar ? 'polar-day' : 'day',
    startMinutes: first,
    endMinutes: last,
    maxElevationDeg,
  };
}

/**
 * Hold a time inside a daylight window.
 *
 * @param {number} minutes Requested minutes after local solar midnight.
 * @param {object} window Output of {@link daylightWindow}.
 * @returns {number} The clamped time.
 */
export function clampToDaylight(minutes, window) {
  if (window.kind === 'polar-night') return window.startMinutes;
  return Math.min(window.endMinutes, Math.max(window.startMinutes, minutes));
}

/**
 * What a scene lets the viewer offer: a real sun, or an illustrative one.
 *
 * Everything comes from the scene's own `lighting` block. A scene with no
 * recorded coordinates gets the illustrative branch even if it has a CRS,
 * because converting projected coordinates to latitude and longitude needs a
 * projection library the browser does not have, and a location guessed in the
 * viewer would be exactly the invented place these rules forbid.
 *
 * @param {object|null} meta A scene's metadata.
 * @param {{azimuthDeg: number, elevationDeg: number}} fallback The angle the
 *   viewer already uses for scenes with no sun of their own.
 * @returns {object} `{mode, latitude, longitude, dateISO, minutes, azimuthDeg,
 *   elevationDeg, note}`. `mode` is `solar` or `illustrative`.
 */
export function sceneSunContext(meta, fallback) {
  const lighting = (meta && meta.lighting) || null;
  const lat = lighting ? lighting.latitude : null;
  const lon = lighting ? lighting.longitude : null;
  const instant = lighting ? lighting.instant_utc : null;
  const note = (lighting && lighting.note) || '';

  if (Number.isFinite(lat) && Number.isFinite(lon) && instant) {
    const when = new Date(instant);
    if (!Number.isNaN(when.getTime())) {
      const { dateISO, minutes } = utcToSolarTime(when, lon);
      const position = solarPosition(lat, lon, when);
      return {
        mode: 'solar',
        latitude: lat,
        longitude: lon,
        dateISO,
        minutes: Math.round(minutes),
        azimuthDeg: position.azimuthDeg,
        elevationDeg: position.elevationDeg,
        note,
      };
    }
  }
  return {
    mode: 'illustrative',
    latitude: null,
    longitude: null,
    dateISO: null,
    minutes: null,
    azimuthDeg: fallback.azimuthDeg,
    elevationDeg: fallback.elevationDeg,
    note,
  };
}

/**
 * Format minutes after midnight as `HH:MM`.
 *
 * @param {number} minutes Minutes after local solar midnight.
 * @returns {string} The clock face, with no timezone implied.
 */
export function formatSolarTime(minutes) {
  const total = Math.round(minutes);
  const hh = String(Math.floor(total / 60) % 24).padStart(2, '0');
  const mm = String(total % 60).padStart(2, '0');
  return `${hh}:${mm}`;
}

/**
 * One line describing the sun, for the panel and for a recorded caption.
 *
 * The same function serves both so a clip cannot describe the sun differently
 * from the viewer -- in particular, cannot acquire a time the panel never
 * showed.
 *
 * @param {object} state `{mode, dateISO, minutes, azimuthDeg, elevationDeg}`.
 * @returns {string} Plain text, no markup.
 */
export function sunLabel(state) {
  const angle = `azimuth ${Math.round(state.azimuthDeg)}°, `
    + `elevation ${Math.round(state.elevationDeg)}°`;
  if (state.mode !== 'solar') {
    // No place, no date, no clock. An invented one of any of the three would
    // read as a measurement of when the image was taken.
    return `Illustrative lighting — ${angle}. This scene has no coordinates, `
      + 'so there is no date or time of day to show.';
  }
  return `${state.dateISO}, ${formatSolarTime(state.minutes)} local solar time `
    + `— ${angle}.`;
}

/**
 * What to say when a date has no usable daylight at all.
 *
 * @param {object} window Output of {@link daylightWindow}.
 * @returns {string} A sentence, or '' on an ordinary day.
 */
export function daylightLabel(window) {
  if (window.kind === 'polar-night') {
    return 'The sun does not rise at this place on this date, so there is no '
      + 'daylight to show. Pick another date.';
  }
  if (window.kind === 'polar-day') {
    return 'The sun does not set at this place on this date: the whole 24 hours '
      + 'are daylight.';
  }
  return '';
}
