"""Recover Makemake from TESS full-frame images, blind to its path.

    python tess_makemake.py 23|50 [--data DIRECTORY] [--device cpu|cuda] [--step 0.02] [--removals 3] [--batch 32]

A 99 x 99 pixel cutout of the full-frame images of camera 1, CCD 2 in sector 23 (30 minute cadence, 2020-03-19 to 2020-04-15) or sector 50 (10 minute cadence, 2022-03-27 to 2022-04-21), about Makemake's path, from MAST's TESScut. Makemake moves 3 pixels a day at a distance of about 53 au. Each frame loses a plane fitted to its background, the frames are averaged in bins of 3 hours, and each bin is compared with the median of the bins 1.5 to 3 days before and after it. The point spread function is the TESS pixel response function of the camera and CCD at the cutout's position (https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/). The search tries every motion of 1 to 5 pixels a day in steps of `--step`, at 11 distances from 35 to 100 au whose parallax from TESS's own orbit curves the track, then takes out the strongest source. Makemake's position and motion from JPL Horizons are used only to check the answer.

Needs astropy and astroquery: pip install planetes[examples]. The cutout is about 240 MB.
"""
import argparse
import time
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
from astroquery.jplhorizons import Horizons
from astroquery.mast import Tesscut

import planetes

CENTRES = {23: (196.963, 23.911), 50: (198.450, 22.974)}  # RA, Dec of the cutout centre (degrees)
SIDE, BIN_DAYS = 99, 0.125
RATE_MIN, RATE_MAX = 1.0, 5.0  # pixels a day
DISTANCES = np.geomspace(35.0, 100.0, 11)  # au
BRIGHT = 30.0  # pixels whose reference is over this many times the frame's noise (stars) are left out of the frame
PRF_URL = "https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/start_s0004/cam1_ccd2/"
PRF_ROWS, PRF_COLUMNS = (1, 513, 1025, 1536, 2048), (45, 557, 1069, 1580, 2092)  # the grid of reference positions of the PRF files
PRF_STAMP = "tess2019107181901-prf-1-2-row{row:04d}-col{col:04d}.fits"


def fetch(url, path):
    import urllib.request

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def prf_kernel(directory, first_row, first_column):
    """The 13 x 13 pixel response of a point source at the middle of the cutout (https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/00README.txt): each file holds 9 samples per pixel over 13 x 13 pixels with the source at sample 58; the CCD columns are 44 beyond those of the cutout."""
    row, column = first_row + SIDE // 2, first_column + SIDE // 2 + 44
    i = int(np.clip(np.searchsorted(PRF_ROWS, row, side="right") - 1, 0, len(PRF_ROWS) - 2))
    j = int(np.clip(np.searchsorted(PRF_COLUMNS, column, side="right") - 1, 0, len(PRF_COLUMNS) - 2))
    wr = float(np.clip((row - PRF_ROWS[i]) / (PRF_ROWS[i + 1] - PRF_ROWS[i]), 0, 1))
    wc = float(np.clip((column - PRF_COLUMNS[j]) / (PRF_COLUMNS[j + 1] - PRF_COLUMNS[j]), 0, 1))
    image = 0.0
    for di, dj, weight in ((0, 0, (1 - wr) * (1 - wc)), (0, 1, (1 - wr) * wc), (1, 0, wr * (1 - wc)), (1, 1, wr * wc)):
        name = PRF_STAMP.format(row=PRF_ROWS[i + di], col=PRF_COLUMNS[j + dj])
        image = image + weight * fits.getdata(fetch(PRF_URL + name, directory / name)).astype(float)
    stamp = image[58 - 54:58 + 54 + 1:9, 58 - 54:58 + 54 + 1:9]  # offsets -6 to +6 pixels, a sample at each pixel centre
    return (stamp / stamp.sum()).astype("float32")


def background_plane(frames):
    """Each frame less a plane fitted to its pixels, with the stars clipped away over three passes."""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE]
    plane = np.stack([np.ones(SIDE * SIDE), (xx - SIDE // 2).ravel(), (yy - SIDE // 2).ravel()], axis=1)
    out = np.empty_like(frames)
    for k, frame in enumerate(frames):
        flat = np.where(np.isfinite(frame), frame, np.nanmedian(frame)).ravel().astype(float)
        keep = np.ones_like(flat, bool)
        for _ in range(3):
            coefficient = np.linalg.lstsq(plane[keep], flat[keep], rcond=None)[0]
            residual = flat - plane @ coefficient
            keep = residual < 3 * 1.4826 * np.median(np.abs(residual))
        out[k] = residual.reshape(SIDE, SIDE)
    return out


def horizons_track(time, wcs, centre_pixel):
    """Makemake's pixel at each time, and the curvature that the parallax of a fixed point at each of DISTANCES adds to a track, as seen from TESS (JPL Horizons: https://astroquery.readthedocs.io/en/latest/jplhorizons/jplhorizons.html; TESS is body -95, observer 500@-95)."""
    knots = np.linspace(time[0] - 0.1, time[-1] + 0.1, 120)
    jd = knots + 2457000.0
    tess, ra, dec = [], [], []
    for start in range(0, len(jd), 30):  # the query goes in the URL, so a long list of epochs is refused
        part = list(jd[start:start + 30])
        vectors = Horizons(id="-95", location="500@0", epochs=part, id_type=None).vectors(refplane="earth")
        tess += list(np.stack([np.asarray(vectors[k], float) for k in "xyz"], 1))
        eph = Horizons(id="136472;", location="500@-95", epochs=part, id_type=None).ephemerides(quantities="1")
        ra += list(eph["RA"])
        dec += list(eph["DEC"])
    tess = np.array(tess)
    mx, my = wcs.world_to_pixel(SkyCoord(np.array(ra, float) * u.deg, np.array(dec, float) * u.deg))
    makemake = np.stack([np.interp(time, knots, mx), np.interp(time, knots, my)], 1)
    centre = wcs.pixel_to_world(*centre_pixel)
    unit = np.array([centre.cartesian.x.value, centre.cartesian.y.value, centre.cartesian.z.value])
    t_mid = (time[0] + time[-1]) / 2
    mid_tess = np.array([np.interp(t_mid, knots, tess[:, k]) for k in range(3)])
    shapes = []
    for d in DISTANCES:
        direction = (mid_tess + d * unit) - tess
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        sky = SkyCoord(x=direction[:, 0], y=direction[:, 1], z=direction[:, 2], representation_type="cartesian")
        x, y = wcs.world_to_pixel(SkyCoord(sky.spherical.lon, sky.spherical.lat))
        shapes.append(np.stack([np.interp(time, knots, x), np.interp(time, knots, y)], 1))
    return makemake, np.array(shapes)


def straight_line_removed(path, time, t_mid):
    line = np.stack([np.ones_like(time), time - t_mid], 1)
    return path - line @ np.linalg.lstsq(line, path, rcond=None)[0]


def detect(sector, data, cutout=None, device=None, step=0.02, removals=3, batch=32):
    """Search one sector: the binned frames, the tracks, Horizons' truth, and the removal sequence with the z map of the first search."""
    data = Path(data)
    data.mkdir(parents=True, exist_ok=True)
    if cutout is None:
        ra, dec = CENTRES[sector]
        found = Tesscut.download_cutouts(coordinates=SkyCoord(ra * u.deg, dec * u.deg), size=SIDE, sector=sector, path=str(data))
        cutout = Path(found["Local Path"][0])
    with fits.open(cutout) as hdus:
        table, wcs = hdus[1].data, WCS(hdus[2].header)
        good = table["QUALITY"] == 0
        time_days = np.asarray(table["TIME"][good], float)
        flux = np.asarray(table["FLUX"][good], np.float32)
        first_column, first_row = hdus[1].header["1CRV4P"], hdus[1].header["2CRV4P"]
    print(f"{len(time_days)} good frames over {time_days[-1] - time_days[0]:.2f} d")
    flat = background_plane(flux)
    bins = np.floor((time_days - time_days[0]) / BIN_DAYS).astype(int)
    keys = np.unique(bins)
    binned = np.array([flat[bins == k].mean(axis=0) for k in keys])
    bin_time = np.array([time_days[bins == k].mean() for k in keys])
    counts = np.array([(bins == k).sum() for k in keys], np.float32)
    t_mid = (time_days[0] + time_days[-1]) / 2
    makemake, curvature = horizons_track(time_days, wcs, (SIDE // 2, SIDE // 2))
    line = np.stack([np.ones_like(time_days), time_days - t_mid], 1)
    curved = [straight_line_removed(c, time_days, t_mid) for c in curvature]
    shapes = np.array([[np.interp(bin_time, time_days, c[:, k]) for k in range(2)] for c in curved]).transpose(0, 2, 1)
    fits_ = []  # Makemake's track is a straight line plus the curvature of its distance
    for k, c in enumerate(curved):
        coefficient = np.linalg.lstsq(line, makemake - c, rcond=None)[0]
        residual = makemake - c - line @ coefficient
        fits_.append((float(np.sqrt((residual**2).sum(1).mean())), k, coefficient))
    rms, best, truth = min(fits_, key=lambda f: f[0])
    print(f"Horizons: Makemake at pixel ({truth[0][0]:.2f}, {truth[0][1]:.2f}) at the middle time, rate ({truth[1][0]:+.3f}, {truth[1][1]:+.3f}) pixels a day, distance {DISTANCES[best]:.1f} au, the track fits to {rms:.3f} pixel")
    psf = prf_kernel(data, first_row, first_column)
    frames = planetes.Frames(binned, bin_time, psf, planetes.time_window(bin_time, 1.5, 3.0), weights=np.broadcast_to(counts[:, None, None], binned.shape).copy())
    trials = planetes.Trials.grid(RATE_MAX, step, RATE_MIN, shapes)
    print(f"{len(bin_time)} bins, {len(trials)} tracks")
    began = time.time()
    taken = planetes.remove(frames, trials, bright=BRIGHT, device=device, stop_removals=removals, batch=batch, keep_maps=True)
    seconds = time.time() - began
    print(f"removal in {seconds:.0f} s")
    return {"bright": BRIGHT, "frames": frames, "trials": trials, "shapes": shapes, "taken": taken, "truth": truth, "distance": float(DISTANCES[best]), "track": makemake, "track_rms": rms, "bin_time": bin_time, "time": time_days, "wcs": wcs, "seconds": seconds}


def check(found):
    """Print the removal sequence and compare the first source with Horizons: its fitted track (the straight line from its start pixel plus the curvature of its distance) against Horizons' position at each bin, and its rate against the straight line fitted to Horizons."""
    truth = found["truth"]
    frames, trials = found["frames"], found["trials"]
    for k, source in enumerate(found["taken"], 1):
        fitted = source["fitted"] or {}
        print(f"{k}  z {source['z']:6.1f}  pixel ({fitted.get('x', 0):.2f}, {fitted.get('y', 0):.2f})  rate ({fitted.get('vx', 0):+.3f}, {fitted.get('vy', 0):+.3f}) pixels a day  flux {fitted.get('flux', 0):.2f}")
    first = found["taken"][0]["fitted"]
    horizons = np.array([np.interp(frames.times, found["time"], found["track"][:, k]) for k in range(2)]).T
    near = planetes.compare_track(first, trials, frames.times, frames.reference_time, horizons, rate=truth[1])
    print(f"the first source's track is {near['rms']:.2f} pixel rms and {near['maximum']:.2f} pixel at most from Horizons over the bins, its start pixel {near['start']:.2f} pixel from Horizons at the mean time of the bins, and its rate {near['rate']:.3f} pixel a day from Horizons'")
    assert near["rms"] < 1.0 and near["rate"] < 0.1, "the strongest source is not Makemake"
    return near["rms"], near["rate"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sector", type=int, choices=sorted(CENTRES))
    parser.add_argument("--data", default="planetes-data", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--step", default=0.02, type=float, help="the grid of motions, pixels a day")
    parser.add_argument("--cutout", type=Path, help="a TESScut file already downloaded")
    parser.add_argument("--removals", default=3, type=int, help="how many sources to take out")
    parser.add_argument("--batch", default=32, type=int, help="tracks scored at once; a GPU does better with 256")
    arguments = parser.parse_args()
    check(detect(arguments.sector, arguments.data, arguments.cutout, arguments.device, arguments.step, arguments.removals, arguments.batch))


if __name__ == "__main__":
    main()
