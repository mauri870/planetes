"""Recover a known brown dwarf from the unWISE time-resolved W2 coadds, blind to where it is.

    python wise_dwarf.py 0855|0410 [--data DIRECTORY] [--device cpu|cuda]

The two fields are WISE J085510.83-071442.5 (a Y dwarf, W2 = 13.82) and WISEPA J041022.71+150248.5 (a late-T dwarf); their motions and parallaxes are from Kirkpatrick et al. 2021 (ApJS 253, 7, arXiv:2011.11616). The images are one 256 x 256 pixel cutout of the W2 coadd of each half-yearly visit of a 2048 x 2048 pixel tile (Meisner et al. 2018, AJ 156, 69; the files of the author's staging tree). The search tries every motion of 1 to 10 arcsec a year on a 0.2 arcsec a year grid at four parallaxes, takes out the strongest source, fits it and searches again. The published position and motion are used only to check the answer.

The download is about 0.5 GB and goes to DIRECTORY (default ./planetes-data). Needs astropy: pip install planetes[examples].
"""
import argparse
import time
import urllib.request
from pathlib import Path

import numpy as np
from astropy.coordinates import get_body_barycentric, solar_system_ephemeris
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.ndimage import maximum_filter

import planetes

ROOT = "https://portal.nersc.gov/project/cosmo/temp/ameisner"
PIXEL = 2.75  # arcsec
SIZE = 256
BRIGHT = 30.0  # pixels whose reference is over this many times the frame's noise are left out
FIELDS = {  # position at its epoch (MJD), motion east and north (arcsec a year) and parallax (arcsec), Kirkpatrick et al. 2021
    "0855": {"tile": "1342m076", "ra": 133.780984, "dec": -7.243932, "mjd": 57633.39, "mu": (-8.1237, 0.6732), "parallax": 0.4390},
    "0410": {"tile": "0626p151", "ra": 62.596159, "dec": 15.043733, "mjd": 57064.58, "mu": (0.9603, -2.2194), "parallax": 0.1513},
}
LIMIT, STEP, FLOOR = 10.0, 0.2, 1.0  # arcsec a year
PARALLAXES = (0.0, 0.15, 0.30, 0.45)  # arcsec


def fetch(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def parallax_factors(mjd, ra, dec):
    """(towards east, towards north) in arcsec per arcsec of parallax at each time, from the Earth's barycentric position (astropy's built-in ephemeris). WISE orbits the Earth, close enough for a parallax of 0.4 arcsec."""
    with solar_system_ephemeris.set("builtin"):
        position = get_body_barycentric("earth", Time(np.asarray(mjd), format="mjd", scale="utc"))
    x, y, z = (position.x.to_value("au"), position.y.to_value("au"), position.z.to_value("au"))
    a, d = np.radians(ra), np.radians(dec)
    return np.stack([x * np.sin(a) - y * np.cos(a), x * np.cos(a) * np.sin(d) + y * np.sin(a) * np.sin(d) - z * np.cos(d)], axis=1)


def load(field, directory):
    """Cutouts of the epoch images and exposure counts about the target, the scan direction and mean time of each epoch, the target's pixel at the mean time, and a wide region of each epoch for the point spread function."""
    index = fits.open(fetch(f"{ROOT}/tr_neo11_index-mjd-forward.fits", directory / "tr_neo11_index-mjd-forward.fits"))[1].data
    rows = index[(index["COADD_ID"] == field["tile"]) & (index["BAND"] == 2)]
    rows = rows[np.argsort(rows["EPOCH"])]
    mjd, forward = np.array(rows["MJDMEAN"], dtype=float), np.array(rows["FORWARD"], dtype=int)
    reference_time = mjd.mean()
    years = (reference_time - field["mjd"]) / 365.25
    ra = field["ra"] + field["mu"][0] * years / 3600 / np.cos(np.radians(field["dec"]))
    dec = field["dec"] + field["mu"][1] * years / 3600
    images, counts, wide = [], [], []
    for epoch in rows["EPOCH"]:
        stem = f"neo11/e{int(epoch):03d}/{field['tile'][:3]}/{field['tile']}/unwise-{field['tile']}-w2"
        name = f"{field['tile']}-e{int(epoch):03d}"
        with fits.open(fetch(f"{ROOT}/{stem}-img-m.fits", directory / f"{name}-img-m.fits")) as handle:
            header, image = handle[0].header, handle[0].data.astype("float32")
        with fits.open(fetch(f"{ROOT}/{stem}-n-m.fits.gz", directory / f"{name}-n-m.fits.gz")) as handle:
            n = handle[0].data.astype("float32")
        wcs = WCS(header)
        x, y = (int(round(float(v))) for v in wcs.all_world2pix(ra, dec, 0))
        x0, y0 = (min(max(v - SIZE // 2, 0), 2048 - SIZE) for v in (x, y))
        images.append(image[y0:y0 + SIZE, x0:x0 + SIZE])
        counts.append(n[y0:y0 + SIZE, x0:x0 + SIZE])
        wx, wy = (min(max(v - 512, 0), 1024) for v in (x, y))
        wide.append(image[wy:wy + 1024, wx:wx + 1024])
    cut = wcs[y0:y0 + SIZE, x0:x0 + SIZE]
    return {"images": np.array(images), "counts": np.array(counts), "wide": np.array(wide), "forward": forward, "mjd": mjd, "target": tuple(float(v) for v in cut.all_world2pix(ra, dec, 0))}


def point_spread(loaded, half=5):
    """For each scan direction, the median of the normalised stamps of isolated stars in the median of its epochs."""
    out = []
    for direction in (0, 1):
        reference = np.median(loaded["wide"][loaded["forward"] == direction], axis=0)
        reference = reference - np.median(reference)
        sigma = 1.4826 * np.median(np.abs(reference))
        tops = np.argwhere((reference == maximum_filter(reference, 21)) & (reference > 50 * sigma) & (reference < 3000))
        stamps = []
        for y, x in tops:
            if half + 5 <= y < reference.shape[0] - half - 5 and half + 5 <= x < reference.shape[1] - half - 5:
                stamp = reference[y - half:y + half + 1, x - half:x + half + 1]
                ring = reference[y - half - 5:y + half + 6, x - half - 5:x + half + 6].copy()
                ring[5:-5, 5:-5] = 0
                if ring.max() < 0.2 * reference[y, x]:
                    stamps.append(stamp / stamp.sum())
        assert len(stamps) >= 10, f"{len(stamps)} isolated stars in direction {direction}"
        psf = np.clip(np.median(np.array(stamps), axis=0), 0, None)
        out.append((psf / psf.sum()).astype("float32"))
        print(f"point spread function of direction {direction}: {len(stamps)} stars, peak {out[-1].max():.3f}")
    return np.array(out)


def detect(name, data, device=None):
    """Search one field: the frames, the tracks, the epoch times in years, the target's published values, and the removal sequence with the z map of the first search."""
    field = FIELDS[name]
    loaded = load(field, Path(data))
    years = loaded["mjd"] / 365.25
    factors = parallax_factors(loaded["mjd"], field["ra"], field["dec"])
    # pixels: x runs west, y north; a motion of (east, north) arcsec a year is (-east, north) / PIXEL pixels a year
    shapes = np.stack([np.stack([-p * factors[:, 0] / PIXEL, p * factors[:, 1] / PIXEL], axis=1) for p in PARALLAXES])
    trials = planetes.Trials.grid(LIMIT / PIXEL, STEP / PIXEL, FLOOR / PIXEL, shapes)
    frames = planetes.Frames(loaded["images"], years, point_spread(loaded), planetes.same_group(loaded["forward"]), weights=loaded["counts"], psf_index=loaded["forward"])
    print(f"{len(years)} epochs, {len(trials)} tracks, target at pixel ({loaded['target'][0]:.1f}, {loaded['target'][1]:.1f})")
    began = time.time()
    taken = planetes.remove(frames, trials, bright=BRIGHT, device=device, keep_maps=True)
    seconds = time.time() - began
    print(f"removal sequence in {seconds:.0f} s")
    return {"bright": BRIGHT, "field": field, "loaded": loaded, "frames": frames, "trials": trials, "shapes": shapes, "taken": taken, "seconds": seconds}


def check(found):
    """Print the removal sequence and compare the first source with the published position and motion."""
    field, loaded = found["field"], found["loaded"]
    for k, source in enumerate(found["taken"], 1):
        fitted = source["fitted"] or {}
        east, north = -fitted.get("vx", 0.0) * PIXEL, fitted.get("vy", 0.0) * PIXEL
        print(f"{k:2d}  z {source['z']:7.1f}  pixel ({fitted.get('x', 0):.2f}, {fitted.get('y', 0):.2f})  motion east {east:+.3f} north {north:+.3f} arcsec/yr  flux {fitted.get('flux', 0):.0f}")
    first = found["taken"][0]["fitted"]
    east, north = -first["vx"] * PIXEL, first["vy"] * PIXEL
    miss = np.hypot(east - field["mu"][0], north - field["mu"][1])
    off = np.hypot(first["x"] - loaded["target"][0], first["y"] - loaded["target"][1])
    print(f"published motion {field['mu'][0]:+.3f}, {field['mu'][1]:+.3f}: the first source is {miss:.3f} arcsec/yr and {off:.2f} pixel from it")
    assert miss < 0.05 and off < 1.0, "the strongest source is not the published dwarf"
    return miss, off


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("field", choices=sorted(FIELDS))
    parser.add_argument("--data", default="planetes-data", type=Path)
    parser.add_argument("--device", default=None)
    arguments = parser.parse_args()
    check(detect(arguments.field, arguments.data, arguments.device))


if __name__ == "__main__":
    main()
