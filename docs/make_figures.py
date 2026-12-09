"""The animations of the README: a recovery of Makemake in TESS sector 23 and of WISE J0855-0714, each one GIF.

usage: python docs/make_figures.py makemake|wise0855 [--data DIRECTORY] [--device cpu|cuda] [--step 0.02] [--cutout FILE] [--cache FILE.pkl]

The search is examples/detections/tess_makemake.py or wise_dwarf.py, run on public data (the download goes to DIRECTORY). With --cache the result of the search is kept in FILE and read back on the next run, so that the figures can be redrawn without the search. The numbers of the captions in README.md are the ones this script prints under "caption numbers".
Writes docs/NAME.gif: three panels side by side, a fixed view of the sky with the static sky subtracted and the target circled along its track, the z map of the first search, and the stack along the fitted track built up frame by frame.
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import AsinhNorm, Normalize  # noqa: E402
from scipy.ndimage import shift as ndshift  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "examples" / "detections"))
import planetes  # noqa: E402

HALF = 14  # pixels about the source in the stacked images: the panels are 2 HALF + 1 pixels wide


def stacks(found, source, hx=None, hy=None):
    """The matched-filter maps of every frame shifted back along the fitted track to the source's start pixel: (frames, 2 hy + 1, 2 hx + 1) of the signal to noise of each frame, and of the stack through each frame (hx and hy default to HALF)."""
    hx, hy = hx or HALF, hy or HALF
    frames, trials = found["frames"], found["trials"]
    prepared = planetes.prepare(frames, found.get("bright"))
    path = trials.path(source["vx"], source["vy"], source["shape"], frames.times, frames.reference_time)
    x0, y0 = source["x"], source["y"]
    cx, cy = int(round(x0)), int(round(y0))
    top = np.zeros((len(path), 2 * hy + 1, 2 * hx + 1))
    bottom = np.zeros_like(top)
    for e, (dx, dy) in enumerate(path):
        for target, maps in ((top, prepared.numerator[e]), (bottom, prepared.denominator[e])):
            shifted = ndshift(maps, (-dy - (y0 - cy), -dx - (x0 - cx)), order=1, mode="constant")
            target[e] = shifted[cy - hy:cy + hy + 1, cx - hx:cx + hx + 1]
    typical = np.median(bottom[bottom > 0])  # the weight of a well covered pixel of one frame
    covered = bottom >= 0.5 * typical  # where the weight is less (the edge of the data, or pixels left out because a star makes the reference over `bright` sigma) top / sqrt(bottom) is not a signal to noise
    single = np.where(covered, top / np.sqrt(np.where(bottom > 0, bottom, 1)), 0.0)
    total_top, total_bottom = np.cumsum(top, axis=0), np.cumsum(bottom, axis=0)
    counts = np.arange(1, len(bottom) + 1)[:, None, None]
    covered_stack = total_bottom >= 0.5 * typical * counts
    stack = np.where(covered_stack, total_top / np.sqrt(np.where(total_bottom > 0, total_bottom, 1)), 0.0)
    if SMOOTH:
        from scipy.ndimage import gaussian_filter

        single = np.array([gaussian_filter(a, SMOOTH) for a in single])
        stack = np.array([gaussian_filter(a, SMOOTH) for a in stack])
    single, stack = np.ma.masked_array(single, mask=~covered), np.ma.masked_array(stack, mask=~covered_stack)  # drawn as neutral gray, not as a colour of the scale
    return single, stack, path


STRETCH = "linear"
CMAP = "magma"
ZCMAP = "viridis"
SKY_SMOOTH = 0.8  # sigma in pixels of the Gaussian applied to the sky frames of the first panel
SMOOTH = 0.0  # sigma in data pixels of a Gaussian applied to the displayed stacks; 0 for none


def stretch(low, high):
    """The display stretch between low and high, the same for every frame of an animation so that the growth of the stack stays visible: linear, or asinh (linear within a few units of zero)."""
    return AsinhNorm(linear_width=2.0, vmin=low, vmax=high) if STRETCH == "asinh" else Normalize(vmin=low, vmax=high)


def colour_map():
    """The colour map with the left-out pixels in a neutral gray."""
    cmap = matplotlib.colormaps[CMAP].copy()
    cmap.set_bad("0.55")
    return cmap


def global_palette_gif(frames, durations, path, reserved=()):
    """Write RGB frames as a GIF with one palette for all of them: colours made adaptively from three frames, then the `reserved` colours (the colour bar's gradient, sampled at 64 steps) added, so that the gradient keeps its colours where a palette made for each frame spends all 256 on the image and bands it."""
    from PIL import Image

    images = [Image.fromarray(f) for f in frames]
    montage = Image.fromarray(np.concatenate([frames[len(frames) // 2], frames[-1], frames[0]], axis=0))
    free = 256 - len(reserved)
    adaptive = montage.quantize(colors=free, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    colours = adaptive.getpalette()[:3 * free]
    colours += [int(round(255 * v)) for rgb in reserved for v in rgb[:3]]
    colours += [0] * (768 - len(colours))
    palette = Image.new("P", (1, 1))
    palette.putpalette(colours)
    quantised = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
    quantised[0].save(path, save_all=True, append_images=quantised[1:], duration=durations, loop=0, optimize=False)


def sky_frames(found, source, margin=12):
    """The images with the static sky subtracted, cropped to one fixed window, and the target's position in each frame: (frames, window rows, window columns) of the image minus the median over the frames (NaN as zero), the window's lower-left corner, and the target's (x, y) in window pixels for every frame. The window is a square that holds the whole track and `margin` pixels more on each side, so the target moves across a view that does not move."""
    frames, trials = found["frames"], found["trials"]
    path = trials.path(source["vx"], source["vy"], source["shape"], frames.times, frames.reference_time)
    xs, ys = source["x"] + path[:, 0], source["y"] + path[:, 1]
    images = np.asarray(frames.images, dtype=float)
    residual = np.nan_to_num(images - np.nanmedian(images, axis=0), nan=0.0)
    rows, columns = images.shape[1:]
    side = int(np.ceil(max(xs.max() - xs.min(), ys.max() - ys.min()))) + 2 * margin + 1  # a square window, so that the panel is as large as the others
    side = min(side, rows, columns)
    left = int(np.clip(round((xs.min() + xs.max()) / 2 - side / 2), 0, columns - side))
    bottom = int(np.clip(round((ys.min() + ys.max()) / 2 - side / 2), 0, rows - side))
    right, top = left + side, bottom + side
    return residual[:, bottom:top, left:right], (left, bottom), xs - left, ys - bottom


def render(found, source, name, z_truth, label, arcsec_per_pixel, bar_arcsec, bar_label):
    """One GIF of three panels of the same size in a row: a fixed view of the sky with the static sky subtracted, a circle on the target in each frame and a faint line along its whole track; the z map of the first search with its circle (its colour bar beside it); and the stack along the fitted track, built up frame by frame with its running signal to noise. The first panel's colour scale is set by the target's own brightness (the median of the smoothed residual at the target over the frames), not by a percentile of the image, which a bright star would dominate. The images are drawn with bilinear interpolation."""
    from matplotlib.patches import Circle
    from scipy.ndimage import gaussian_filter

    hx = hy = 20
    single, stack, path = stacks(found, source, hx, hy)
    count = len(single)
    valid = [e for e in range(count) if stack[e][hy, hx] is not np.ma.masked]
    chosen = np.array(valid)[np.unique(np.linspace(0, len(valid) - 1, min(len(valid), 32)).astype(int))]
    sky, _, xs, ys = sky_frames(found, source)
    sky = np.array([gaussian_filter(frame, SKY_SMOOTH) for frame in sky])
    peak = float(np.median([sky[e][int(round(ys[e])), int(round(xs[e]))] for e in range(count)]))
    limit = 1.6 * max(peak, 1e-6)
    fig = plt.figure(figsize=(10.5, 3.6), dpi=100, facecolor="white")
    one, two, three = (fig.add_axes([x, 0.15, 0.265, 0.72]) for x in (0.035, 0.345, 0.715))
    colour_bar_axis = fig.add_axes([0.625, 0.15, 0.012, 0.72])
    extent = (-hx - 0.5, hx + 0.5, -hy - 0.5, hy + 0.5)
    level = float(np.percentile(stack[-1].compressed(), 99.9))
    left = one.imshow(sky[chosen[0]], origin="lower", cmap=CMAP, interpolation="bilinear", norm=AsinhNorm(linear_width=limit / 4, vmin=-limit / 3, vmax=limit))
    ring = Circle((xs[chosen[0]], ys[chosen[0]]), 3.0, fill=False, color="cyan", lw=1.4)
    one.add_patch(ring)
    one.plot(xs, ys, color="cyan", lw=0.8, alpha=0.35)
    height, width = sky.shape[1:]
    bar = bar_arcsec / arcsec_per_pixel
    one.plot([width * 0.05, width * 0.05 + bar], [height * 0.06] * 2, color="white", lw=2)
    one.text(width * 0.05 + bar / 2, height * 0.095, bar_label, color="white", ha="center", fontsize=8)
    right = three.imshow(stack[chosen[0]], origin="lower", cmap=colour_map(), interpolation="bilinear", norm=stretch(-4, level), extent=extent)
    one.set_title("the sky, static sky subtracted", fontsize=10)
    for axis in (one, three):
        axis.set_xticks([])
        axis.set_yticks([])
    stack_title = three.set_title("stack", fontsize=10)
    z_panel(two, found, found["taken"][0], z_truth, label, colour_bar_axis)
    two.title.set_fontsize(9)
    rendered = []
    for e in chosen:
        left.set_data(sky[e])
        ring.center = (xs[e], ys[e])
        right.set_data(stack[e])
        stack_title.set_text(f"stack of {e + 1} of {count} frames: S/N {float(stack[e][hy, hx]):.1f}")
        fig.canvas.draw()
        rendered.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    durations = [120] * len(rendered)
    durations[-1] = 2120
    global_palette_gif(rendered, durations, HERE / f"{name}.gif", reserved=[matplotlib.colormaps[ZCMAP](v) for v in np.linspace(0, 1, 64)])
    plt.close(fig)
    return float(stack[-1][hy, hx]), len(valid), int(valid[0]), rendered[0].shape


def z_panel(axis, found, source, truth_xy, label, colour_bar_axis=None):
    z = source["z_map"]
    shown = axis.imshow(np.where(np.isfinite(z), z, np.nan), origin="lower", cmap=ZCMAP, interpolation="bilinear", norm=stretch(0, float(np.nanpercentile(z, 99.99))))
    axis.plot(*truth_xy, "o", mfc="none", mec="k", ms=16, mew=1, ls="none")
    axis.set_title(label, fontsize=8)
    axis.figure.colorbar(shown, cax=colour_bar_axis, label="best z of the start pixel") if colour_bar_axis is not None else axis.figure.colorbar(shown, ax=axis, shrink=0.8, label="best z of the start pixel")
    axis.set_xlabel("x (pixel)")
    axis.set_ylabel("y")
    return shown


def numbers_makemake(found):
    """The numbers of the Makemake caption, and the position of Horizons' start pixel for the z map's circle."""
    source = found["taken"][0]
    fitted = source["fitted"]
    truth = found["truth"]
    t_mid = (found["time"][0] + found["time"][-1]) / 2
    expected = truth[0] + truth[1] * (found["frames"].reference_time - t_mid)  # the start pixel of Horizons' straight line, at the mean time of the bins
    path = found["trials"].path(fitted["vx"], fitted["vy"], fitted["shape"], found["frames"].times, found["frames"].reference_time)
    horizons = np.array([np.interp(found["bin_time"], found["time"], found["track"][:, k]) for k in range(2)]).T
    gap = np.hypot(*(np.array([fitted["x"], fitted["y"]]) + path - horizons).T)
    return expected, {"z": source["z"], "x": fitted["x"], "y": fitted["y"], "rate_off": float(np.hypot(fitted["vx"] - truth[1][0], fitted["vy"] - truth[1][1])), "gap_max": float(gap.max()), "gap_rms": float(np.sqrt((gap**2).mean())), "bins": len(horizons), "seconds": found["seconds"], "tracks": len(found["trials"])}


def numbers_wise(found):
    from wise_dwarf import PIXEL

    source = found["taken"][0]
    fitted = source["fitted"]
    field, loaded = found["field"], found["loaded"]
    east, north = -fitted["vx"] * PIXEL, fitted["vy"] * PIXEL
    return {"z": source["z"], "x": fitted["x"], "y": fitted["y"], "off": float(np.hypot(fitted["x"] - loaded["target"][0], fitted["y"] - loaded["target"][1])), "east": east, "north": north, "mu": field["mu"], "parallax_grid": [0.0, 0.15, 0.30, 0.45][source["shape"]], "parallax": field["parallax"], "epochs": len(loaded["mjd"]), "seconds": found["seconds"], "tracks": len(found["trials"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", choices=["makemake", "wise0855"])
    parser.add_argument("--data", default="planetes-data", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--step", default=0.02, type=float)
    parser.add_argument("--cutout", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--batch", default=32, type=int)
    parser.add_argument("--stretch", default="linear", choices=["linear", "asinh"])
    parser.add_argument("--out", type=Path, help="a directory for the files, default docs/")
    parser.add_argument("--cmap", default=None)
    parser.add_argument("--half", type=int, default=None, help="half the width of the stack panels, pixels")
    parser.add_argument("--smooth", type=float, default=0.0)
    arguments = parser.parse_args()
    global STRETCH, HERE, CMAP, ZCMAP, HALF, SMOOTH
    STRETCH = arguments.stretch
    if arguments.cmap:
        CMAP = ZCMAP = arguments.cmap
    HALF = arguments.half or HALF
    SMOOTH = arguments.smooth
    if arguments.out:
        HERE = arguments.out
    if arguments.cache and arguments.cache.exists():
        found = pickle.loads(arguments.cache.read_bytes())
    elif arguments.which == "makemake":
        import tess_makemake

        found = tess_makemake.detect(23, arguments.data, arguments.cutout, arguments.device, arguments.step, removals=1, batch=arguments.batch)
        if arguments.cache:
            arguments.cache.write_bytes(pickle.dumps(found))  # before the check, so that a failed check does not lose the search
        tess_makemake.check(found)
    else:
        import wise_dwarf

        found = wise_dwarf.detect("0855", arguments.data, arguments.device)
        if arguments.cache:
            arguments.cache.write_bytes(pickle.dumps(found))
        wise_dwarf.check(found)
    source = found["taken"][0]["fitted"]
    if arguments.which == "makemake":
        expected, numbers = numbers_makemake(found)
        name, truth, label = "makemake", (expected[0], expected[1]), "z map of the first search (circle: Horizons' start pixel)"
        scale = (21.0, 300.0, "5 arcmin")  # arcsec per TESS pixel (https://heasarc.gsfc.nasa.gov/docs/tess/the-tess-mission.html), the scale bar in arcsec and its label
    else:
        numbers = numbers_wise(found)
        name, truth, label = "wise0855", found["loaded"]["target"], "z map of the first search (circle: published position)"
        from wise_dwarf import PIXEL

        scale = (PIXEL, 30.0, "30 arcsec")
    final = render(found, source, name, truth, label, *scale)
    print("caption numbers:", {**numbers, "gif (final S/N, frames with data, first frame with data, pixels)": final})


if __name__ == "__main__":
    main()
