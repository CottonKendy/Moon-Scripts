"""
Moon_AltAz_Stacker_beta.py                                  Version 1.3 beta

A Siril Python script (runs inside Siril 1.4+, through sirilpy) that stacks
still images of the Moon taken on an alt-az mount.

WHY IT EXISTS
  On an alt-az mount the Moon turns in the frame. Siril's planetary
  registration only shifts frames, it never turns them, so the middle of the
  disc lines up and everything else smears into arcs around it.

  Tracking mount:  rate = 15.04 deg/hour * cos(latitude) * cos(azimuth) / cos(altitude)
  Smear at the limb (pixels) = Moon radius (pixels) * angle (radians)

  When the mount is left still and nudged to recentre, the turn arrives in
  steps, one at each nudge, instead of smoothly. A formula driven by the clock
  gets that wrong (and is useless if the camera clock is off), so this script
  MEASURES the angle of every frame from the lunar surface itself. That also
  covers bumped or re-seated cameras.

WHAT IT DOES
  1. Finds the Moon in every frame and rates the frame's sharpness.
  2. Finds each frame's rotation by unwrapping the disc around its centre and
     matching it with the reference, at any angle.
  3. Refines shift, rotation and scale with several hundred surface patches.
  4. Measures the small leftover wobble of each patch (seeing) and undoes it.
  5. Applies all of that in ONE resampling step from the original pixels, so
     detail is not softened by interpolating again and again.
     Every frame gets a score from 0 (the softest of the session) to 100 (the
     sharpest), and the real detail it holds compared with the sharpest one. If
     even a score of 0 holds nearly all the detail, all frames are worth using.
  6. Averages the frames. Sharper areas of each frame count for more, so soft
     frames can stay in without dragging the result down. Stray pixels are
     rejected.

INPUT   One or more folders of FITS, TIFF, or camera raw (CR2, NEF, ARW...).
        Folders with different shutter speeds can be mixed.
        Your original files are only ever read, never changed.
OUTPUT  A linear 32-bit FITS the size of your frames (or, if you ask for it,
        cropped to a square around the Moon), plus a .csv with every frame's
        rotation, sharpness and whether it was used.

DARKS AND FLATS (optional)
  Give a folder of each, or only one of them. Darks remove hot pixels and fixed
  patterns, flats remove dust shadows and uneven brightness. With camera raw
  files both are applied to the bare sensor data, before the colours are worked
  out. Use the same kind of file for all: raw with raw, FITS with FITS.

SHARPEST PATCHES (optional)
  Good seeing comes and goes in patches. This keeps, for every patch of the
  Moon, only the frames that are sharpest there. It needs plenty of frames,
  because every patch then averages fewer of them.

EARTHSHINE
  For long exposures that show the dark side of a crescent Moon and blow out
  the crescent. The script then ignores the crescent and its glare, finds the
  Moon from the edge of its dark side, and aligns on the dark surface. Give it
  a normal stack of the crescent, taken minutes apart, and it also saves a blend
  of the two. The blend is measured light from your two stacks, with the
  brightness range squeezed to fit a screen. Nothing is painted in: where
  neither stack has detail, the area simply stays smooth.
  Beta: also meant for a Moon up to about half lit. So far tested on simulated
  frames only.

LINE UP TWO PICTURES
  For editing two pictures of the Moon as layers in Photoshop, GIMP and the
  like. Picture 1 stays exactly as it is. Picture 2 is turned, moved and resized
  so that both Moons sit on top of each other. For pictures from different
  nights it is also turned like a globe, because the Moon shows a slightly
  different side each night. Both are saved as 16-bit TIFFs of
  the same size, with their own brightness and colour. Parts that picture 2
  doesn't cover are black. FITS, TIFF, PNG, JPEG and camera raw all work.

COMMAND LINE (optional, no window):
  pyscript Moon_AltAz_Stacker_beta.py "D:/Moon/lights" [more folders]
           [-best=75] [-out="D:/Moon/result"] [-nolocal] [-noweight] [-noreject]
           [-nocolour] [-noneutral] [-crop] [-patches=50]
           [-darks="D:/Moon/darks"] [-flats="D:/Moon/flats"]
           [-earthshine] [-crescent="D:/Moon/Moon stacks/crescent.fit"] [-glow=30]
  pyscript Moon_AltAz_Stacker_beta.py "D:/Moon/one.fit" "D:/Moon/two.fit" -lineup
           [-out="D:/Moon/layers"]
"""

import csv
import math
import os
import queue
import shutil
import struct
import sys
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import sirilpy as s

s.ensure_installed("numpy", "astropy")
try:
    import cv2
except ImportError:
    s.ensure_installed("opencv-python-headless")
    import cv2
import numpy as np
from astropy.io import fits

VERSION = "1.3 beta"
MIN_SIRIL_VERSION = "1.4.0"

FITS_EXT = {".fit", ".fits", ".fts"}
TIFF_EXT = {".tif", ".tiff"}
RAW_EXT = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".raf", ".rw2", ".pef"}
PICTURE_EXT = {".png", ".jpg", ".jpeg"}      # only for lining up two pictures

CROP = 1.30        # half-size of the cached crop, in Moon radii
CANVAS = 1.20      # half-size of the alignment area and cropped output, in Moon radii
REF_FRAMES = 20    # sharpest frames averaged into the alignment reference
MIN_MATCH = 0.35   # lowest acceptable match with the reference (0..1)
CLIP_LIMIT = 0.05  # share of blown-out disc pixels that rules a frame out


class Cancelled(Exception):
    pass


class StackError(Exception):
    """A problem the user can act on. Shown as a plain message."""


@dataclass
class Frame:
    path: Path
    index: int
    time: str = ""
    exposure: float = 0.0
    cache: Path = None
    offset: float = 0.0                 # cached = (raw - offset) * gain
    gain: float = 1.0
    origin: tuple = (0, 0)              # where the cached crop sits in the frame
    shape: tuple = (0, 0)               # rows, columns of the whole frame
    centre: tuple = (0.0, 0.0)          # Moon centre in the cached crop
    radius: float = 0.0
    sky: np.ndarray = None              # per channel
    level: np.ndarray = None            # mean disc brightness above sky
    presharp: float = 0.0               # first sharpness estimate
    matrix: np.ndarray = None           # canvas -> cached crop, 2x3
    local: np.ndarray = None            # (gy, gx, 2) seeing shifts
    weights: np.ndarray = None          # (gy, gx) local sharpness
    angle: float = 0.0
    match: float = 0.0
    quality: float = 0.0                # detail held, in percent of the sharpest frame
    score: float = 0.0                  # the same, spread out: 0 = softest, 100 = sharpest
    problem: str = ""
    header: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Reading frames. Everything is returned as float32 (channels, rows, columns)
# with the bottom row first, which is how Siril stores FITS. Mixing row orders
# would mirror some frames, and a mirrored Moon can never be aligned.
# --------------------------------------------------------------------------

def read_image(path: Path, calibration=None):
    ext = path.suffix.lower()
    meta = {}
    if ext in FITS_EXT:
        with fits.open(path, memmap=False) as hdus:
            hdu = next((h for h in hdus if getattr(h, "data", None) is not None), None)
            if hdu is None:
                raise StackError("no image inside")
            data = np.asarray(hdu.data)
            head = hdu.header
            for key in ("DATE-OBS", "EXPTIME", "EXPOSURE", "ISOSPEED", "INSTRUME",
                        "TELESCOP", "XPIXSZ", "YPIXSZ", "FOCALLEN"):
                if key in head:
                    meta[key] = head[key]
            order = str(head.get("ROWORDER", "BOTTOM-UP")).upper()
            mosaic = data.ndim == 2 and "BAYERPAT" in head
        if mosaic:
            raise StackError("still a raw colour mosaic. In Siril's Conversion tab, "
                             "tick Debayer, or give this script the original raw files")
        if data.ndim == 2:
            data = data[None]
        if data.ndim != 3 or data.shape[0] not in (1, 3):
            raise StackError("not a mono or RGB image")
        full = np.iinfo(data.dtype).max if data.dtype.kind in "iu" else 1.0
        # 16-bit FITS arrives as uint16 once astropy applies BZERO
        img = data.astype(np.float32) / np.float32(full)
        if order.startswith("TOP"):
            img = img[:, ::-1]
    elif ext in TIFF_EXT:
        # imdecode rather than imread: imread fails on non-ASCII Windows paths
        data = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
        if data is None:
            raise StackError("could not read this TIFF")
        full = np.iinfo(data.dtype).max if data.dtype.kind in "iu" else 1.0
        img = data.astype(np.float32) / np.float32(full)
        img = img[None] if img.ndim == 2 else np.moveaxis(img[..., 2::-1], -1, 0)
        img = img[:, ::-1]
    elif ext in RAW_EXT:
        import rawpy
        with rawpy.imread(str(path)) as raw:
            if calibration:
                burnt = calibration.apply_raw(raw)
            # Linear, no white balance, no auto brightness, and user_flip=0 so
            # the camera's orientation sensor can't turn some frames by 90 deg.
            data = raw.postprocess(
                gamma=(1, 1), no_auto_bright=True, output_bps=16, user_flip=0,
                user_wb=[1, 1, 1, 1], output_color=rawpy.ColorSpace.raw)
        img = np.moveaxis(data, -1, 0).astype(np.float32)[:, ::-1] / np.float32(65535)
        meta.update(raw_details(path))
        if calibration:
            meta["burnt"] = burnt[::-1]
    else:
        raise StackError("unsupported file type")
    if not meta.get("DATE-OBS"):
        meta["DATE-OBS"] = datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    img = np.nan_to_num(np.ascontiguousarray(img), copy=False)
    if calibration and ext not in RAW_EXT:
        img, meta["burnt"] = calibration.apply_image(img)
    return img, meta


def burnt_pixels(values, floor):
    """Blown-out areas sit in a flat plateau at the top value, whatever that
    value is (a Canon raw tops out well below its limit)."""
    top = values.max()
    return values > top - 0.004 * (top - floor)


class Calibration:
    """Master dark and master flat, and how to apply them to a frame."""

    def __init__(self, darks, flats, average, log):
        """average(files, read, label) returns the mean of read(file)."""
        self.shape = None
        self.dark = self.gain = None
        self.dark_details = {}
        sets = [(name, list_images([folder])) for name, folder in
                (("darks", darks), ("flats", flats)) if folder]
        for name, files in sets:
            if not files:
                raise StackError(f"The folder with {name} has no images in it.")
        kinds = {p.suffix.lower() in RAW_EXT for _, files in sets for p in files}
        if len(kinds) > 1:
            raise StackError("Darks and flats must be the same kind of file: all camera raw, "
                             "or all FITS or TIFF.")
        self.raw = kinds.pop()
        if self.raw:
            s.ensure_installed("rawpy")
        if not self.raw and not darks:
            raise StackError("With FITS or TIFF files, flats need darks too. Without them the "
                             "camera's zero level isn't known. Raw files don't have this limit.")
        read = self._raw_values if self.raw else lambda p: read_image(p)[0]
        for name, files in sets:
            mean = average(files, read, f"Reading {name}")
            if name == "darks":
                self.dark = mean
                if self.raw:
                    self.dark_details = raw_details(files[0])
            else:
                self.gain = self._gain(mean)
            log(f"Using {len(files)} {name}")

    # Raw values are kept relative to the black level

    @staticmethod
    def _sensor(raw):
        """The bare sensor data, and the black level and colour of every pixel."""
        data = raw.raw_image_visible
        if data is None or data.ndim != 2:
            raise StackError("this kind of raw file can't be calibrated")
        colours = raw.raw_colors_visible
        return data, np.asarray(raw.black_level_per_channel, np.float32)[colours], colours

    def _raw_values(self, path):
        import rawpy
        with rawpy.imread(str(path)) as raw:
            data, black, colours = self._sensor(raw)
            self.colours = colours.copy()
            self.white = float(raw.white_level) - float(black.min())
            return data - black

    def _gain(self, flat):
        """What to multiply by so an evenly lit field comes out even. Every colour
        is judged by itself, which leaves the colour balance alone."""
        if self.raw:
            level = float(np.median(flat[::7, ::7])) / self.white
            groups = [(flat, self.colours == c) for c in np.unique(self.colours)]
        else:
            flat = flat - np.median(self.dark[:, ::7, ::7], axis=(1, 2))[:, None, None]
            level = float(np.median(flat[:, ::7, ::7]))
            groups = [(plane, slice(None)) for plane in flat]
        if level < 0.02:
            raise StackError("The flats are too dark. Expose them to about half of the range.")
        if level > 0.93:
            raise StackError("The flats are overexposed. Expose them to about half of the range.")
        gain = np.empty_like(flat)
        for k, (plane, where) in enumerate(groups):
            values = plane[where]
            out = gain if self.raw else gain[k]
            out[where] = values.mean() / np.maximum(values, 0.1 * values.mean())
        # Scaled to never brighten, so no highlight can be pushed past the top
        return gain / np.float32(np.percentile(gain[..., ::3, ::3], 99.5))

    def _check(self, shape):
        master = self.dark if self.dark is not None else self.gain
        if master.shape != shape:
            size = lambda q: f"{q[-1]} x {q[-2]}" + (" colour" if len(q) == 3 and q[0] == 3 else "")
            raise StackError(f"the darks or flats are {size(master.shape)} pixels but this frame "
                             f"is {size(shape)}")

    def _apply(self, values):
        if self.dark is not None:
            values = values - self.dark
        return values * self.gain if self.gain is not None else values

    def apply_raw(self, raw):
        """Calibrates the sensor data in place. Returns the blown-out pixels,
        which have to be found first: a flat makes their level uneven."""
        if not self.raw:
            raise StackError("these are raw files, so the darks and flats must be raw files too")
        data, black, _ = self._sensor(raw)
        self._check(data.shape)
        burnt = burnt_pixels(data, float(black.min())).astype(np.uint8)
        values = self._apply(data - black) + black
        data[:] = np.clip(np.rint(values), 0, 65535).astype(data.dtype)
        return cv2.dilate(burnt, np.ones((2, 2), np.uint8))

    def apply_image(self, img):
        if self.raw:
            raise StackError("the darks and flats are raw files, so the frames must be raw too")
        self._check(img.shape)
        floor = float(np.median(img[:, ::9, ::9]))
        burnt = np.max([burnt_pixels(c, floor) for c in img], axis=0).astype(np.uint8)
        return self._apply(img), burnt


def raw_details(path):
    """Time, shutter speed and ISO of a TIFF-based raw such as CR2. Nice to have:
    nothing depends on them."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            tags = im.getexif().get_ifd(0x8769)
        out = {}
        if tags.get(33434):
            out["EXPTIME"] = float(tags[33434])
        if tags.get(34855):
            iso = tags[34855]
            out["ISOSPEED"] = float(iso[0] if isinstance(iso, tuple) else iso)
        if tags.get(36867):
            out["DATE-OBS"] = datetime.strptime(
                str(tags[36867]).strip("\0 "), "%Y:%m:%d %H:%M:%S").isoformat()
        return out
    except Exception:
        return {}


def list_images(folders):
    """Every usable image, in name order, folder by folder. When a folder has
    both raws and other formats of the same shot (RAW+JPEG style), the raw
    wins, so a shot is never counted twice."""
    out, seen = [], set()
    for folder in folders:
        files = [p for p in sorted(Path(folder).iterdir(), key=lambda p: p.name.lower())
                 if p.is_file() and p.suffix.lower() in FITS_EXT | TIFF_EXT | RAW_EXT]
        raws = {p.stem.lower() for p in files if p.suffix.lower() in RAW_EXT}
        for p in files:
            if p.suffix.lower() not in RAW_EXT and p.stem.lower() in raws:
                continue
            key = p.resolve()
            if key not in seen:
                seen.add(key)
                out.append(p)
    return out


# --------------------------------------------------------------------------
# Finding the Moon
# --------------------------------------------------------------------------

def luminance(img):
    """Green carries the best detail: it is where an achromat focuses best and
    where a Bayer sensor has the most pixels."""
    return img[1] if img.shape[0] == 3 else img[0]


def fit_circle(pts):
    A = np.c_[pts, np.ones(len(pts))]
    a, b, c = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    return a / 2, b / 2, math.sqrt(max(c + (a * a + b * b) / 4, 0))


def find_moon(lum):
    """Moon centre and radius from its bright limb. RANSAC keeps the points
    that lie on one circle, so the terminator of a partial phase and the
    picture edges are ignored."""
    step = 2
    small = cv2.resize(lum, None, fx=1 / step, fy=1 / step, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 1.5)
    lo, hi = np.percentile(small[::4, ::4], [1, 99.8])
    if hi - lo < 1e-4:
        raise StackError("no Moon found (blank frame)")
    u8 = (np.clip((small - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_OTSU)
    mask = (u8 > otsu * 0.6).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise StackError("no Moon found")
    pts = max(contours, key=cv2.contourArea)[:, 0].astype(np.float64)
    h, w = small.shape
    inside = (pts[:, 0] > 2) & (pts[:, 1] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] < h - 3)
    pts = pts[inside]
    if len(pts) < 60:
        raise StackError("no Moon found")
    rng = np.random.default_rng(1)
    best, best_n = None, 0
    for _ in range(300):
        x, y, r = fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if not 20 < r < 3 * max(h, w):
            continue
        ok = np.abs(np.hypot(pts[:, 0] - x, pts[:, 1] - y) - r) < 1.5
        if ok.sum() > best_n:
            best, best_n = ok, int(ok.sum())
    if best is None or best_n < 0.25 * len(pts):
        raise StackError("the Moon's edge is not a clean circle")
    x, y, r = fit_circle(pts[best])
    # INTER_AREA halving puts small pixel i over full pixels 2i and 2i+1
    return (x + 0.5) * step - 0.5, (y + 0.5) * step - 0.5, r * step


def disc_mask(shape, centre, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (xx - centre[0]) ** 2 + (yy - centre[1]) ** 2 <= radius ** 2


def wide_blur(img, sigma):
    """A Gaussian blur, done at reduced size when it is wide. Same result to
    within a fraction of a percent, many times faster."""
    k = int(sigma // 4)
    if k < 2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    small = cv2.resize(img, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def bandpass(img, fine, coarse):
    return cv2.GaussianBlur(img, (0, 0), fine) - wide_blur(img, coarse)


# --------------------------------------------------------------------------
# Rotation: unwrap the disc to (angle, radius) and slide it along the angle
# --------------------------------------------------------------------------

N_ANGLE, N_RADIUS = 2048, 256


def unwrap(lum, centre, radius):
    polar = cv2.warpPolar(lum, (N_RADIUS, N_ANGLE), centre, radius * 0.95,
                          cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)
    polar = polar[:, N_RADIUS // 5:]
    # Remove slow shading. Wrap in angle so 0 and 360 degrees join up.
    pad = np.concatenate([polar[-128:], polar, polar[:128]])
    polar = polar - cv2.GaussianBlur(pad, (0, 0), 24)[128:-128]
    lim = 4 * polar.std() + 1e-12
    polar = np.clip(polar, -lim, lim)
    # Outer rings cover more surface than inner ones
    polar = polar * np.sqrt(np.linspace(0.2, 0.95, polar.shape[1], dtype=np.float32))
    return np.fft.rfft(polar, axis=0)


def rotation_between(ref_fft, fft):
    """Degrees the frame is turned relative to the reference, and how well the
    two match at that angle (0..1)."""
    corr = np.fft.irfft((np.conj(ref_fft) * fft).sum(axis=1), n=N_ANGLE)

    def energy(f):
        return np.fft.irfft((np.abs(f) ** 2).sum(axis=1), n=N_ANGLE)[0]

    k = int(np.argmax(corr))
    a, b, c = corr[k - 1], corr[k], corr[(k + 1) % N_ANGLE]
    den = a - 2 * b + c
    sub = 0.5 * (a - c) / den if den else 0.0
    ang = (k + sub) * 360.0 / N_ANGLE
    return (ang + 180) % 360 - 180, float(b / math.sqrt(energy(ref_fft) * energy(fft) + 1e-30))


# --------------------------------------------------------------------------
# The engine
# --------------------------------------------------------------------------

def free_memory():
    """Bytes of memory free right now, or a cautious guess if unknown."""
    try:
        if os.name == "nt":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("total", "free", "page_total", "page_free",
                                                      "virtual_total", "virtual_free", "extended")]
            status = Status(length=ctypes.sizeof(Status))
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return min(status.free, status.page_free)
        else:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable"):
                        return int(line.split()[1]) * 1024
    except (OSError, AttributeError, ValueError):
        pass
    return 4e9


class MoonStacker:
    stem = "Moon"
    min_match, min_patches, use_local = MIN_MATCH, 25, True
    patch_share, search = 7, 10       # patch = radius / 7, moves up to 10 px
    no_match = "too little sharp surface to match (blurred, or a very thin crescent)"

    def __init__(self, folders, log=print, progress=lambda msg, f: None,
                 cancel=None, work_dir=None, darks=None, flats=None):
        self.folders = [Path(f) for f in folders]
        self.darks, self.flats = darks, flats
        self.calibration = None
        self.log, self.progress = log, progress
        self.cancel = cancel or threading.Event()
        self.work_dir = work_dir
        self.cache_dir = None
        self.frames = []
        self.radius = 0.0
        self.workers = max(1, min(12, (os.cpu_count() or 2) - 1))
        self.colour_shift = None
        self.reference = None

    # -- helpers ----------------------------------------------------------

    def _map(self, fn, items, message, start=0.0, end=1.0, workers=None):
        """Runs fn over items on several threads, with progress and cancel."""
        items = list(items)
        done, lock = [0], threading.Lock()

        def job(item):
            if self.cancel.is_set():
                raise Cancelled()
            result = fn(item)
            with lock:
                done[0] += 1
                self.progress(f"{message} ({done[0]} of {len(items)})",
                              start + (end - start) * done[0] / len(items))
            return result

        cv2.setNumThreads(1)     # the parallelism is per frame
        with ThreadPoolExecutor(workers or self.workers) as pool:
            futures = [pool.submit(job, i) for i in items]
            try:
                return [f.result() for f in futures]
            except BaseException:
                for f in futures:
                    f.cancel()
                raise

    def _room_for(self, bytes_each, reserve=0):
        """How many frames to work on at once without filling the memory."""
        room = 0.7 * free_memory() - reserve
        return int(np.clip(room / bytes_each, 1, self.workers))

    def close(self):
        if self.cache_dir and self.cache_dir.exists():
            shutil.rmtree(self.cache_dir, ignore_errors=True)
        self.cache_dir = None

    def _load(self, fr):
        """The cached crop: sky removed, all frames at the same brightness."""
        img = np.load(fr.cache).astype(np.float32)
        img *= np.float32(1 / 65535 / fr.gain)
        img += np.float32(fr.offset)
        return self._normalise(img, fr)

    def _load_whole(self, fr):
        """The same, for the whole frame, read from the original file. Caching
        whole frames would take up to 100 MB of disk each."""
        return self._normalise(read_image(fr.path, self.calibration)[0], fr)

    @staticmethod
    def _normalise(img, fr):
        for c in range(img.shape[0]):
            img[c] -= fr.sky[c]
            img[c] /= fr.level[c]
        return img

    # -- step 1: look at every frame ----------------------------------------

    def analyse(self):
        files = list_images(self.folders)
        if len(files) < 2:
            raise StackError("Found fewer than 2 images. Choose a folder that directly "
                             "contains your FITS, TIFF or raw files.")
        if any(p.suffix.lower() in RAW_EXT for p in files):
            s.ensure_installed("rawpy")
        base = Path(self.work_dir) if self.work_dir else self.folders[0].parent
        base.mkdir(parents=True, exist_ok=True)
        self.cache_dir = Path(tempfile.mkdtemp(prefix="_moon_temp_", dir=base))
        self.frames = [Frame(p, i) for i, p in enumerate(files)]
        self.log(f"Reading {len(files)} images from {len(self.folders)} folder(s)")
        if self.darks or self.flats:
            self.calibration = Calibration(self.darks, self.flats, self._average_files, self.log)
        # The first frame shows how much memory the rest will need
        self._map(self._inspect_safely, self.frames[:1], "Reading the first frame", 0.0, 0.01)
        rows, cols = self.frames[0].shape
        if not rows:
            rows, cols = 3500, 5300
        self._map(self._inspect_safely, self.frames[1:], "Reading frames", 0.01, 0.45,
                  self._room_for(rows * cols * 40 + 1e8))

        self._compare_darks()

        good = [f for f in self.frames if not f.problem]
        if len(good) < 2:
            reasons = "; ".join(sorted({f.problem for f in self.frames if f.problem}))
            raise StackError(f"No usable frames. {reasons}")
        self.radius = float(np.median([f.radius for f in good]))
        for f in good:
            if abs(f.radius / self.radius - 1) > 0.03:
                f.problem = "the Moon's edge doesn't match the other frames"
        channels = {len(f.sky) for f in good if not f.problem}
        if len(channels) > 1:
            raise StackError("Some images are colour and some are mono. Stack them separately.")
        self._align_all()
        self._summary()

    def _average_files(self, files, read, label):
        total, count, lock = None, len(files), threading.Lock()

        def add(path):
            nonlocal total
            try:
                img = read(path)
            except (StackError, OSError, ValueError) as e:
                raise StackError(f"{path.name}: {e}")
            with lock:
                if total is None:
                    total = np.zeros(img.shape, np.float32)
                elif total.shape != img.shape:
                    raise StackError(f"{path.name} has a different size than the others in "
                                     "its folder.")
                total += img
        self._map(add, files, label, 0.0, 0.0, self._room_for(5e8))
        return total / np.float32(count)

    def _compare_darks(self):
        """Darks only fit when they were shot like the Moon frames."""
        mine = self.calibration.dark_details if self.calibration else {}
        light = next((f.header for f in self.frames if not f.problem), {})
        for key, name in (("ISOSPEED", "ISO"), ("EXPTIME", "exposure")):
            a, b = float(mine.get(key) or 0), float(light.get(key) or 0)
            if a and b and max(a / b, b / a) > 1.5:
                self.log(f"Note: the darks have a different {name} than the Moon frames "
                         f"({a:.4g} and {b:.4g}). Darks work best when both match.")

    def _inspect_safely(self, fr):
        try:
            self._inspect(fr)
        except (StackError, OSError, ValueError) as e:
            fr.problem = str(e) or type(e).__name__

    def _inspect(self, fr):
        img, meta = read_image(fr.path, self.calibration)
        burnt = meta.pop("burnt", None)
        fr.header, fr.shape = meta, img.shape[1:]
        fr.time = str(meta["DATE-OBS"])
        fr.exposure = float(meta.get("EXPTIME", meta.get("EXPOSURE", 0)) or 0)
        lum = luminance(img)
        x, y, r = find_moon(lum)
        h, w = lum.shape
        half = int(math.ceil(r * CROP))
        x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
        x1, y1 = min(w, int(x) + half + 1), min(h, int(y) + half + 1)

        # Odd steps, so every position of the sensor's colour pattern is sampled
        yy, xx = np.ogrid[:h:3, :w:3]
        sky_px = img[:, ::3, ::3][:, np.hypot(xx - x, yy - y) > r * 1.12]
        if sky_px.shape[1] < 60:
            raise StackError("no sky visible around the Moon")
        fr.sky = np.median(sky_px, axis=1)
        fr.origin = (x0, y0)
        img = img[:, y0:y1, x0:x1]
        lum = luminance(img)
        fr.centre, fr.radius = (x - x0, y - y0), r
        # Judge brightness on the sunlit part only. Averaged over the whole
        # disc, a crescent would look too dark to use.
        face = disc_mask(lum.shape, fr.centre, r * 0.97)
        above = cv2.GaussianBlur(lum, (0, 0), 3) - fr.sky[len(img) // 2]
        face &= above > 0.15 * np.percentile(above[face], 99.5)
        if face.sum() < 500:
            raise StackError("too little of the Moon is lit")
        fr.level = np.array([c[face].mean() for c in img]) - fr.sky
        if (fr.level <= 1e-5).any():
            raise StackError("the Moon is too dark to use")
        inner = face & disc_mask(lum.shape, fr.centre, r * 0.9)
        if inner.sum() <= 0.05 * r * r:
            inner = face
        if burnt is not None:
            share = burnt[y0:y1, x0:x1][inner].mean()
        else:
            share = max(burnt_pixels(c[inner], fr.sky.min()).mean() for c in img)
        if share > CLIP_LIMIT:
            raise StackError("overexposed, surface detail is lost")

        detail = bandpass(lum, 1.5, 4.0) / fr.level[-1 if len(img) == 1 else 1]
        inner = disc_mask(lum.shape, fr.centre, r * 0.85)
        fr.presharp = float((detail[inner] ** 2).mean() - (
            detail[~disc_mask(lum.shape, fr.centre, r * 1.15)] ** 2).mean())

        self._store(fr, img)

    def _store(self, fr, img):
        """16-bit cache, stretched to the frame's own range: no visible loss."""
        lo, hi = float(img.min()), float(img.max())
        fr.offset, fr.gain = lo, 1.0 / max(hi - lo, 1e-9)
        fr.cache = self.cache_dir / f"{fr.index:05d}.npy"
        np.save(fr.cache, np.rint((img - lo) * (fr.gain * 65535)).astype(np.uint16))

    # -- step 2: rotation and alignment ---------------------------------------

    def _align_all(self):
        good = [f for f in self.frames if not f.problem]
        if len(good) < 2:
            raise StackError("Fewer than 2 usable frames are left.")
        self.size = 2 * int(math.ceil(self.radius * CANVAS)) + 1
        self.mid = (self.size - 1) / 2.0
        self.patch = patch = int(np.clip(self.radius / self.patch_share, 48, 200)) // 2 * 2
        cells = int(self.radius * 0.95 // (patch / 2))
        self.grid = self.mid + (patch / 2) * np.arange(-cells, cells + 1)

        first = max(good, key=lambda f: f.presharp)
        self.reference = first
        first.matrix = self._matrix(first, 0.0)
        ref_img = self._warp_lum(self._load(first), first.matrix)
        self._set_reference(ref_img)
        # A pass over the sharpest frames, averaged: less noise, and the seeing
        # wobble of any single frame is evened out.
        pool = sorted(good, key=lambda f: -f.presharp)[:REF_FRAMES]
        self._map(lambda f: self._align(f, local=False), pool,
                  "Building reference", 0.45, 0.52)
        pool = [f for f in pool if not f.problem]
        if not pool:
            raise StackError("The frames could not be matched with each other.")
        mean = np.zeros((self.size, self.size), np.float64)
        for f in pool:
            mean += self._warp_lum(self._load(f), f.matrix)
        self._set_reference((mean / len(pool)).astype(np.float32))

        self._map(self._align, good, "Measuring rotation", 0.52, 1.0)
        good = [f for f in good if not f.problem]
        if len(good) < 2:
            raise StackError("The frames could not be matched with each other.")
        best = np.percentile([f.quality for f in good], 98)
        for f in good:
            f.quality = float(np.clip(f.quality / best, 0.01, 1.0) * 100)
            f.weights = f.weights / best
        self._score(good)
        # Angles are reported relative to the first frame in time
        zero = good[0].angle
        for f in good:
            f.angle = (f.angle - zero + 180) % 360 - 180
        self._measure_colour_shift(good)

    def _score(self, good):
        """Spreads the frames over 0 to 100, so that they are easy to tell apart.
        A few very bad frames get 0 instead of squeezing all others together."""
        q = np.array([f.quality for f in good])
        low, high = np.percentile(q, [25, 75])
        self.bottom = bottom = max(q.min(), low - 1.5 * (high - low))
        for f in good:
            f.score = (float(np.clip((f.quality - bottom) / (q.max() - bottom), 0, 1) * 100)
                       if q.max() - bottom > 1e-6 else 100.0)

    def verdict(self):
        """Whether the frames really differ enough to leave some out."""
        q = np.array([f.quality for f in self.usable()])
        poor = int((q < self.bottom - 5).sum())
        soft = q[q >= self.bottom - 5].min()
        most = (f"Leave out {poor} much softer frame{'s' if poor > 1 else ''} (score 0). " if poor
                else "")
        who = "the softest of the others keeps" if poor else "even the lowest score keeps"
        if soft >= 90:
            return (f"{most}Your frames are nearly equally sharp: {who} {soft:.0f}% of the detail of "
                    f"your sharpest frame. You can use {'the rest' if poor else 'all of them'}, "
                    "which gives the least noise.")
        who = who.replace("even the lowest score", "the softest one")
        if soft >= 75:
            return (f"{most}Your frames differ a little: {who} {soft:.0f}% of the detail of your "
                    f"sharpest frame. Using {'the rest' if poor else 'all of them'} is still fine. "
                    "Leaving out the lowest scores makes the stack slightly crisper but noisier.")
        return (f"{most}Your frames differ clearly: {who} only {soft:.0f}% of the detail of your "
                "sharpest frame. It is worth using only the sharpest ones.")

    def outcome(self, frames, weight=True, patches=None):
        """What the chosen frames and patches keep and cost, compared with using
        every frame. patches is the share of frames per patch, or None."""
        gx, gy = np.meshgrid(self.grid - self.mid, self.grid - self.mid)
        face = np.hypot(gx, gy) < self.radius * 0.88
        everything = self.usable()
        scale = (np.mean([f.quality for f in everything])
                 / np.mean([f.weights[face].mean() for f in everything]))

        def measure(group, picks=1.0):
            """Detail in percent, and noise, averaged over the face of the Moon with
            the same weights as in the stack."""
            sharp = np.stack([f.weights[face] for f in group])
            light = np.array([np.mean(f.level) for f in group])[:, None]
            w = light * picks * (np.clip(sharp, 0.05, 1.5) ** 2 if weight else 1.0)
            w = w * np.ones_like(sharp)
            total = w.sum(axis=0)
            return (float(((sharp * w).sum(axis=0) / total).mean() * scale),
                    float(np.sqrt((w ** 2 / light).sum(axis=0) / total ** 2).mean()))
        (full, least), (kept, noise) = measure(everything), measure(frames)
        if len(frames) == len(everything):
            text = (f"This choice: {kept:.1f}% of the sharpest frame's detail, with the least "
                    "noise.")
        else:
            text = (f"This choice: {kept:.1f}% of the sharpest frame's detail (all frames: "
                    f"{full:.1f}%), with {noise / least:.1f} times the noise.")
        if not patches:
            return text
        start = f"\nSharpest patches at {patches:.0f}%: "
        if not self.use_local:
            return text + start + "no effect, because earthshine is too faint to judge patches."
        keep = self._patch_count(len(frames), patches)
        if keep >= len(frames):
            return text + start + "no effect with so few frames."
        better, rougher = measure(frames, self._patch_picks(frames, keep)[:, face])
        gain = better - kept
        return (f"{text}{start}each patch of the Moon uses only its own best {keep} of the "
                f"{len(frames)} chosen frames. Detail goes from {kept:.1f}% to {better:.1f}%, noise "
                f"from {noise / least:.1f} to {rougher / least:.1f} times." + (
                    " That is hardly any gain, so it is better left off." if gain < 1 else
                    " That is a clear gain." if gain >= 4 else " That is a small gain."))

    def _features(self, lum, centre):
        """What alignment looks at. For a normal Moon, the image itself."""
        return lum

    def _set_reference(self, lum):
        self.ref_lum = lum
        self.ref_fft = unwrap(lum, (self.mid, self.mid), self.radius)
        self.ref_band = bandpass(lum, 1.0, 12.0)
        self.ref_fine = bandpass(lum, 1.2, 3.5)
        self.ref_fine_power = wide_blur(self.ref_fine ** 2, self.patch / 3)

    def _matrix(self, fr, angle, scale=1.0):
        a = math.radians(angle)
        c, si = math.cos(a) * scale, math.sin(a) * scale
        m = self.mid
        return np.array([[c, -si, fr.centre[0] - c * m + si * m],
                         [si, c, fr.centre[1] - si * m - c * m]], np.float64)

    def _maps(self, matrix, local=None, area=None):
        """Where each output pixel comes from. area = (x, y, width, height) in
        canvas coordinates. The default is the canvas itself."""
        x, y = self._coords(area)
        if local is not None:
            f = self._upsample(local, area)
            x += f[..., 0]
            y += f[..., 1]
        m = matrix.astype(np.float32)
        return m[0, 0] * x + m[0, 1] * y + m[0, 2], m[1, 0] * x + m[1, 1] * y + m[1, 2]

    def _coords(self, area):
        x0, y0, w, h = area or (0, 0, self.size, self.size)
        return np.meshgrid(np.arange(x0, x0 + w, dtype=np.float32),
                           np.arange(y0, y0 + h, dtype=np.float32))

    def _upsample(self, grid, area=None):
        """Patch grid -> every output pixel, smoothly."""
        x, y = self._coords(area)
        start, step = np.float32(self.grid[0]), np.float32(self.grid[1] - self.grid[0])
        x, y = (x - start) / step, (y - start) / step
        return cv2.remap(grid.astype(np.float32), x, y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    def _warp_lum(self, img, matrix, local=None):
        mx, my = self._maps(matrix, local)
        warped = cv2.remap(luminance(img), mx, my, cv2.INTER_CUBIC, borderValue=0)
        return self._features(warped, (self.mid, self.mid))

    def _patch_shifts(self, warped):
        """How far each surface patch sits from its place in the reference."""
        band = bandpass(warped, 1.0, 12.0)
        half, reach = self.patch // 2, self.search
        n = len(self.grid)
        d = np.zeros((n, n, 2), np.float32)
        conf = np.zeros((n, n), np.float32)
        texture = self.ref_band.std()
        for iy, gy in enumerate(self.grid):
            for ix, gx in enumerate(self.grid):
                if math.hypot(gx - self.mid, gy - self.mid) > self.radius * 0.95:
                    continue
                cx, cy = int(round(gx)), int(round(gy))
                y0, x0 = cy - half - reach, cx - half - reach
                if min(x0, y0) < 0 or max(x0, y0) + 2 * (half + reach) > self.size:
                    continue
                tpl = self.ref_band[cy - half:cy + half, cx - half:cx + half]
                win = band[y0:y0 + 2 * (half + reach), x0:x0 + 2 * (half + reach)]
                res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (px, py) = cv2.minMaxLoc(res)
                if not (0 < px < 2 * reach and 0 < py < 2 * reach) or peak < 0.3:
                    continue
                l, r = res[py, px - 1], res[py, px + 1]
                u, b = res[py - 1, px], res[py + 1, px]
                sx = 0.5 * (l - r) / min(l - 2 * peak + r, -1e-6)
                sy = 0.5 * (u - b) / min(u - 2 * peak + b, -1e-6)
                d[iy, ix] = px - reach + sx, py - reach + sy
                conf[iy, ix] = peak ** 2 * min(1.0, tpl.std() / (0.3 * texture))
        return d, conf

    def _fit_similarity(self, d, conf):
        """Shift + rotation + scale that best explain the patch shifts, ignoring
        patches that disagree with the rest."""
        gx, gy = np.meshgrid(self.grid - self.mid, self.grid - self.mid)
        ok = conf > 0
        x, y, w = gx[ok] / self.radius, gy[ok] / self.radius, conf[ok].astype(np.float64)
        dx, dy = d[ok, 0].astype(np.float64), d[ok, 1].astype(np.float64)
        one, zero = np.ones_like(x), np.zeros_like(x)
        A = np.r_[np.c_[one, zero, x, -y], np.c_[zero, one, y, x]]
        b = np.r_[dx, dy]
        rob = np.ones_like(x)
        for _ in range(8):
            sw = np.sqrt(np.r_[w * rob, w * rob])
            p = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)[0]
            res = (b - A @ p).reshape(2, -1)
            dist = np.hypot(res[0], res[1])
            sigma = max(1.5 * np.median(dist), 0.15)
            rob = 1 / (1 + (dist / (2 * sigma)) ** 2)
        tx, ty, sc, ro = p
        m = self.mid
        a, c = 1 + sc / self.radius, ro / self.radius
        # p' = p + d(p), written as a 3x3 around the canvas centre
        step = np.array([[a, -c, tx + m - a * m + c * m],
                         [c, a, ty + m - c * m - a * m], [0, 0, 1]])
        return step

    def _align(self, fr, local=True):
        img = self._load(fr)
        lum = self._features(luminance(img), fr.centre)
        fft = unwrap(lum, fr.centre, self.radius)
        angle, match = rotation_between(self.ref_fft, fft)
        fr.match = match
        if match < self.min_match:
            fr.problem = self.no_match
            return
        matrix = np.vstack([self._matrix(fr, angle), [0, 0, 1]])
        for _ in range(2):
            d, conf = self._patch_shifts(self._warp_lum(img, matrix[:2]))
            if (conf > 0).sum() < self.min_patches:
                fr.problem = self.no_match
                return
            matrix = matrix @ self._fit_similarity(d, conf)
        fr.matrix = matrix[:2]
        fr.angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if abs(scale - 1) > 0.03:
            fr.problem = "could not be aligned reliably"
            return
        if not local:
            return

        # What is left after the whole-disc fit is seeing. Smooth it over
        # neighbouring patches, trust weak patches less, cap the size.
        warped = self._warp_lum(img, fr.matrix)
        d, conf = self._patch_shifts(warped)
        ok = conf > 0
        for k in (0, 1):
            med = np.median(d[ok, k])
            conf = np.where(np.abs(d[..., k] - med) > 6, 0, conf)
        total = cv2.GaussianBlur(conf, (0, 0), 1.0)
        fr.local = np.dstack([cv2.GaussianBlur(d[..., k] * conf, (0, 0), 1.0) / (total + 0.05)
                              for k in (0, 1)])
        if not self.use_local:
            fr.local[:] = 0
        warped = self._warp_lum(img, fr.matrix, fr.local)

        # Sharpness = how much of the reference's fine detail this frame holds.
        # Comparing with the reference means noise doesn't count as detail.
        fine = bandpass(warped, 1.2, 3.5)
        ratio = wide_blur(fine * self.ref_fine, self.patch / 3) / (
            self.ref_fine_power + 1e-12)
        face = disc_mask(ratio.shape, (self.mid, self.mid), self.radius * 0.9)
        num = float((fine[face] * self.ref_fine[face]).sum())
        fr.quality = max(num / float((self.ref_fine[face] ** 2).sum()), 1e-3)
        idx = np.clip(np.rint(self.grid).astype(int), 0, self.size - 1)
        gx, gy = np.meshgrid(self.grid - self.mid, self.grid - self.mid)
        inside = np.hypot(gx, gy) < self.radius * 0.88
        w = np.where(inside, ratio[np.ix_(idx, idx)], fr.quality)
        if not self.use_local:
            w[:] = fr.quality
        fr.weights = cv2.GaussianBlur(np.clip(w, 0.02, None).astype(np.float32), (0, 0), 0.8)

    def _measure_colour_shift(self, good):
        """The air spreads colours along the vertical, so red and blue sit
        slightly off green. On an alt-az mount that direction is fixed in the
        camera frame, so one shift per colour fits every frame."""
        self.colour_shift = np.zeros((len(good[0].sky), 2), np.float32)
        if len(good[0].sky) != 3:
            return
        # Measured on small patches of sunlit surface, so the shadow line and the
        # limb, where the lens blurs blue, have no say.
        half, reach = self.patch // 2, 5
        shifts = []
        for f in sorted(good, key=lambda f: -f.quality)[:7]:
            img = self._load(f)
            lit = (cv2.GaussianBlur(img[1], (0, 0), 3) > 0.15).astype(np.float32)
            lit = cv2.blur(lit, (2 * half, 2 * half))    # sunlit share of each patch
            band = [bandpass(c, 1.2, 10) for c in img]
            h, w = lit.shape
            for gy in range(half + reach, h - half - reach, half):
                for gx in range(half + reach, w - half - reach, half):
                    if (math.hypot(gx - f.centre[0], gy - f.centre[1]) + half
                            > self.radius * 0.93 or lit[gy, gx] < 0.98):
                        continue
                    tpl = band[1][gy - half:gy + half, gx - half:gx + half]
                    row = []
                    for c in (0, 2):
                        win = band[c][gy - half - reach:gy + half + reach,
                                      gx - half - reach:gx + half + reach]
                        res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
                        _, peak, _, (px, py) = cv2.minMaxLoc(res)
                        if peak < 0.5 or not (0 < px < 2 * reach and 0 < py < 2 * reach):
                            break
                        l, r = res[py, px - 1], res[py, px + 1]
                        u, b = res[py - 1, px], res[py + 1, px]
                        row.append((px - reach + 0.5 * (l - r) / min(l - 2 * peak + r, -1e-6),
                                    py - reach + 0.5 * (u - b) / min(u - 2 * peak + b, -1e-6)))
                    if len(row) == 2:
                        shifts.append(row)
        if len(shifts) < 20:
            return              # not enough surface to tell, so leave colours alone
        red, blue = np.median(np.array(shifts), axis=0)
        self.colour_shift[0], self.colour_shift[2] = red, blue

    def _summary(self):
        good = [f for f in self.frames if not f.problem]
        ang = np.array([f.angle for f in good])
        span = float(ang.max() - ang.min())
        self.log(f"Usable frames: {len(good)} of {len(self.frames)}")
        self.log(f"Moon radius: {self.radius:.0f} px")
        self.log(f"Rotation across the session: {span:.2f} degrees. Uncorrected, that "
                 f"smears the limb by {math.radians(span) * self.radius:.0f} px.")
        self.log(self.verdict())
        jumps = np.abs(np.diff(ang))
        if span > 0.3 and (jumps > 0.15).any():
            share = jumps[jumps > 0.15].sum() / max(jumps.sum(), 1e-9)
            if share > 0.5:
                self.log(f"Most of it came in {int((jumps > 0.15).sum())} step(s), as happens "
                         "when a mount is nudged to recentre, not as a steady turn.")
        if self.colour_shift is not None and np.abs(self.colour_shift).max() > 0.05:
            r, b = self.colour_shift[0], self.colour_shift[2]
            self.log(f"Colour offset from green: red {math.hypot(*r):.2f} px, "
                     f"blue {math.hypot(*b):.2f} px")
        reasons = {}
        for f in self.frames:
            if f.problem:
                reasons.setdefault(f.problem, []).append(f.path.name)
        for why, names in reasons.items():
            extra = f" and {len(names) - 3} more" if len(names) > 3 else ""
            self.log(f"Left out {len(names)}: {why} ({', '.join(names[:3])}{extra})")

    # -- step 3: choose and stack -----------------------------------------------

    def usable(self):
        return [f for f in self.frames if not f.problem]

    def best(self, percent):
        ranked = sorted(self.usable(), key=lambda f: -f.quality)
        return ranked[:max(2, int(round(len(ranked) * percent / 100)))]

    def stack(self, frames, local=True, weight=True, reject=True, colour=True, neutral=True,
              crop=False, patches=None):
        """patches: percent of the frames to use for each patch of the Moon, picked
        by sharpness patch by patch. None uses all of them everywhere."""
        if len(frames) < 2:
            raise StackError("Choose at least 2 frames to stack.")
        frames = sorted(frames, key=lambda f: f.index)
        reject = reject and len(frames) >= 4
        nch = len(frames[0].sky)
        # The careful work is done on a square around the Moon, cached as the
        # frames were read. The sky around it is added afterwards.
        area = (0, 0, self.size, self.size)
        shape = (nch, self.size, self.size)
        face = disc_mask(shape[1:], (self.mid, self.mid), self.radius)
        workers = self._room_for(self.size ** 2 * nch * 4 * 9, self.size ** 2 * nch * 8 * 6)
        done = 1.0 if crop else 0.4
        picks = self._pick_patches(frames, patches) if patches else {}
        # Longer exposures collected more light, so they are less noisy
        light = {f.index: float(np.mean(f.level)) for f in frames}
        top = max(light.values())

        def contribution(fr):
            img = self._load(fr)
            mx, my = self._maps(fr.matrix, fr.local if local else None)
            h, w = img.shape[1:]
            inside = ((mx >= 1) & (my >= 1) & (mx <= w - 2) & (my <= h - 2)).astype(np.float32)
            wmap = inside * np.float32(light[fr.index] / top)
            if weight:
                wmap *= np.clip(self._upsample(fr.weights), 0.05, 1.5) ** 2
            if picks:
                wmap *= self._upsample(picks[fr.index])
            out = np.empty(shape, np.float32)
            for c in range(nch):
                dx, dy = self.colour_shift[c] if colour else (0, 0)
                out[c] = cv2.remap(img[c], mx + np.float32(dx), my + np.float32(dy),
                                   cv2.INTER_LANCZOS4, borderValue=0)
            return out, wmap

        def average(limits, start, end):
            total = np.zeros(shape, np.float64)
            square = np.zeros(shape, np.float64) if reject and limits is None else None
            weights = np.zeros(shape, np.float64)
            kept, seen = [0], [0]
            lock = threading.Lock()

            def add(fr):
                img, wmap = contribution(fr)
                w = np.broadcast_to(wmap, shape)
                if limits is not None:
                    # Each frame is judged against the OTHER frames. Judged
                    # against an average that includes itself, a bright streak
                    # in a stack of 10 or fewer could never exceed 3 sigma.
                    centre, spread, all_w, floor2 = limits
                    rest = np.maximum(all_w - w, 1e-6)
                    gap2 = (img - centre) ** 2
                    var = (all_w * spread - w * gap2 * all_w / rest) / rest
                    w = w * (gap2 * (all_w / rest) ** 2 <= 9 * np.maximum(var, floor2))
                part = img * w
                part2 = part * img if square is not None else None
                with lock:
                    np.add(total, part, out=total)
                    np.add(weights, w, out=weights)
                    if square is not None:
                        np.add(square, part2, out=square)
                    if limits is not None:
                        kept[0] += int(np.count_nonzero(w))
                        seen[0] += int(np.count_nonzero(wmap)) * nch
            label = "Stacking" if limits is None else "Rejecting stray pixels"
            self._map(add, frames, label, start, end, workers)
            safe = np.maximum(weights, 1e-9)
            mean = total / safe
            spread = None
            if square is not None:
                spread = np.maximum(square / safe - mean ** 2, 0)
            return mean, spread, weights, 1 - kept[0] / max(seen[0], 1)

        mean, spread, weights, _ = average(None, 0.0, done / 2 if reject else done)
        if reject:
            limits = (mean.astype(np.float32), spread.astype(np.float32),
                      weights.astype(np.float32), np.float32(np.median(spread[:, face])))
            clean, _, weights2, dropped = average(limits, done / 2, done)
            mean = np.where(weights2 > 0, clean, mean)
            self.log(f"Rejected {dropped * 100:.2f}% of pixels as stray")
        mean[weights <= 0] = 0
        if not crop:
            mean, area = self._add_surroundings(mean, weights, frames, light, reject, colour, done)
            face = disc_mask(mean.shape[1:], (self.mid - area[0], self.mid - area[1]), self.radius)

        # At this point the average Moon is neutral grey in every channel. A raw
        # sensor sees it green, so going back to sensor colour is optional.
        # Then one common scale: brightest detail at 0.8, with a small pedestal
        # so sky noise isn't cut off at zero.
        if not neutral:
            for c in range(nch):
                mean[c] *= self.reference.level[c]
        mean *= self._output_scale(mean, face, area)
        return np.clip(mean + 0.005, 0, 1).astype(np.float32)

    @staticmethod
    def _patch_count(frames, percent):
        return max(3, int(round(frames * percent / 100)))

    @staticmethod
    def _patch_picks(frames, keep):
        sharp = np.stack([f.weights for f in frames])
        rank = np.argsort(np.argsort(-sharp, axis=0, kind="stable"), axis=0)
        return (rank < keep).astype(np.float32)

    def _pick_patches(self, frames, percent):
        """For every patch, 1 for the frames that are sharpest there, else 0. The
        patches overlap and fade into each other, so no borders show."""
        keep = self._patch_count(len(frames), percent)
        if not self.use_local:
            self.log("Sharpest patches: not used for earthshine, which is too faint to judge")
            return {}
        if keep >= len(frames):
            return {}
        picks = self._patch_picks(frames, keep)
        # All frames from the limb outwards, or the sky would change there
        gx, gy = np.meshgrid(self.grid - self.mid, self.grid - self.mid)
        picks[:, np.hypot(gx, gy) > self.radius * 0.95] = 1
        self.log(f"Sharpest patches: every patch uses its best {keep} of {len(frames)} frames")
        return {f.index: p for f, p in zip(frames, picks)}

    def _add_surroundings(self, moon, weights, frames, light, reject, colour, start):
        """Puts the finished Moon into the whole frame. The sky around it has no
        surface to line up, so it needs no wobble correction: one plain pass over
        the original files. The output has the reference frame's size, with the
        Moon where that frame had it. Parts only some frames cover use just those."""
        ref, nch = self.reference, len(moon)
        rows, cols = ref.shape
        x0 = int(round(self.mid - ref.origin[0] - ref.centre[0]))
        y0 = int(round(self.mid - ref.origin[1] - ref.centre[1]))
        plane = rows * cols * 4
        if x0 >= 0 and y0 >= 0 and x0 + cols <= self.size and y0 + rows <= self.size:
            return moon[:, y0:y0 + rows, x0:x0 + cols].copy(), (x0, y0, cols, rows)
        shape = (nch, rows, cols)
        total, weight = np.zeros(shape, np.float32), np.zeros(shape[1:], np.float32)
        # For trails: the sample furthest from the sky level (0) is remembered for
        # every pixel, so it can be taken out at the end if it doesn't fit the rest.
        square = np.zeros(shape, np.float32) if reject else None
        peak = np.zeros(shape, np.float32) if reject else None
        peak_w = np.zeros(shape, np.float32) if reject else None
        top = max(light.values())
        locks = [threading.Lock() for _ in range(nch + 1)]

        def add(fr):
            img = self._load_whole(fr)
            h, w = img.shape[1:]
            share = np.float32(light[fr.index] / top)
            # output pixel -> canvas -> this frame
            m = fr.matrix + np.array([[0, 0, fr.origin[0]], [0, 0, fr.origin[1]]])
            m[:, 2] += m[:, :2] @ (x0, y0)

            def turn(plane, how, m):
                return cv2.warpAffine(plane, m, (cols, rows), flags=how | cv2.WARP_INVERSE_MAP)
            seen = np.zeros((h, w), np.uint8)
            seen[1:-1, 1:-1] = 1
            seen = turn(seen, cv2.INTER_NEAREST, m).astype(np.float32) * share
            with locks[nch]:
                np.add(weight, seen, out=weight)
            for c in range(nch):
                shifted = m.copy()
                if colour:
                    shifted[:, 2] += self.colour_shift[c]
                got = turn(img[c], cv2.INTER_LANCZOS4, shifted)
                part = got * seen
                with locks[c]:
                    np.add(total[c], part, out=total[c])
                    if reject:
                        np.multiply(part, got, out=part)
                        np.add(square[c], part, out=square[c])
                        further = (np.abs(got) > np.abs(peak[c])) & (seen > 0)
                        np.copyto(peak[c], got, where=further)
                        np.copyto(peak_w[c], seen, where=further)
        self._map(add, frames, "Adding the sky around the Moon", start, 1.0,
                  self._room_for(plane * nch * 2.6 + plane * 3 + 5e7, plane * nch * 1.5))

        out = np.empty(shape, np.float32)
        ox, oy = -x0, -y0           # the Moon square's corner in the output
        ax, ay = max(0, ox), max(0, oy)
        bx, by = min(cols, ox + self.size), min(rows, oy + self.size)
        moon = moon[:, ay - oy:by - oy, ax - ox:bx - ox]
        # Fade from one to the other over the outer 24 pixels of the square
        gx = np.minimum(np.arange(ax, bx) - ox, ox + self.size - 1 - np.arange(ax, bx))
        gy = np.minimum(np.arange(ay, by) - oy, oy + self.size - 1 - np.arange(ay, by))
        blend = np.clip(np.minimum(gx[None], gy[:, None]) / 24, 0, 1).astype(np.float32)
        for c in range(nch):
            sky = total[c] / np.maximum(weight, 1e-9)
            if reject:
                rest = np.maximum(weight - peak_w[c], 1e-6)
                others = (total[c] - peak[c] * peak_w[c]) / rest
                var = (square[c] - peak[c] ** 2 * peak_w[c]) / rest - others ** 2
                floor2 = np.float32(np.median(var[::5, ::5]))
                stray = ((weight > 2.5 * peak_w[c])
                         & ((peak[c] - others) ** 2 > 25 * np.maximum(var, floor2)))
                np.copyto(sky, others, where=stray)
            sky[weight <= 0] = 0
            mix = blend * (weights[c, ay - oy:by - oy, ax - ox:bx - ox] > 0)
            out[c] = sky
            out[c, ay:by, ax:bx] = sky[ay:by, ax:bx] * (1 - mix) + moon[c] * mix
        return out, (x0, y0, cols, rows)

    def _output_scale(self, mean, face, area):
        return 0.8 / max(np.percentile(mean[:, face], 99.9), 1e-9)

    @staticmethod
    def _new_path(out_dir, stem):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path, n = out_dir / f"{stem}.fit", 2
        while path.exists():
            path, n = out_dir / f"{stem}_{n}.fit", n + 1
        return path

    def save(self, image, frames, out_dir, options, neutral=True):
        path = self._new_path(out_dir, f"{self.stem}_{len(frames)}_of_{len(self.frames)}_frames")
        data = image if image.shape[0] == 3 else image[0]
        head = fits.Header()
        for key, value in self.reference.header.items():
            head[key] = value
        head["DATE-OBS"] = min(f.time for f in frames)
        head["ROWORDER"] = "BOTTOM-UP"
        head["STACKCNT"] = len(frames)
        head["LIVETIME"] = sum(f.exposure for f in frames)
        head["HISTORY"] = f"Moon_AltAz_Stacker {VERSION}: {options}"
        if neutral and image.shape[0] == 3:
            # Sensor colour of this Moon, so an earthshine blend can match it
            for k, v in enumerate(self.reference.level / self.reference.level[1]):
                head[f"MOONCOL{k + 1}"] = float(v)
        fits.PrimaryHDU(data, head).writeto(path)
        used = {f.index for f in frames}
        with open(path.with_suffix(".csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "time", "exposure_s", "rotation_deg", "score_0_to_100",
                        "detail_percent", "used", "note"])
            for f in self.frames:
                w.writerow([f.path.name, f.time, f"{f.exposure:.5g}",
                            "" if f.problem else f"{f.angle:.3f}",
                            "" if f.problem else f"{f.score:.0f}",
                            "" if f.problem else f"{f.quality:.1f}",
                            "yes" if f.index in used else "no", f.problem])
        return path


# --------------------------------------------------------------------------
# Earthshine: the dark side of a crescent Moon
# --------------------------------------------------------------------------

GLOW = 30          # brightness of the earthshine in the blend, in percent


def find_dark_moon(lum):
    """Moon circle in a frame whose lit side is blown out. Glare makes the lit
    side look too big, so only the edge of the dark side is used."""
    h, w = lum.shape
    sky = float(np.median(lum[::9, ::9]))
    smooth = blur3(lum, 2.0)
    top = float(np.percentile(smooth, 99.95))
    if top - sky < 1e-4:
        raise StackError("no crescent found")
    cx, cy, r = dark_edge_guess(lum, sky, top)

    blown = cv2.dilate((smooth > sky + 0.35 * (top - sky)).astype(np.uint8),
                       np.ones((3, 3), np.uint8), iterations=max(3, int(r * 0.02)))
    for reach in (0.10, 0.04):
        # Look outwards along 720 lines for the drop from Moon to sky
        inner, outer_r = r * (1 - reach), r * (1 + reach)
        rad = np.arange(inner, outer_r, 0.5, dtype=np.float32)
        ang = np.radians(np.arange(0, 360, 0.5, dtype=np.float32))[:, None]
        mx = (cx + rad * np.cos(ang)).astype(np.float32)
        my = (cy + rad * np.sin(ang)).astype(np.float32)
        prof = cv2.remap(lum, mx, my, cv2.INTER_LINEAR, borderValue=-1)
        hit = cv2.remap(blown, mx, my, cv2.INTER_NEAREST, borderValue=1)
        clean = (hit.max(axis=1) == 0) & (prof.min(axis=1) > -0.5)
        # Average neighbouring lines to beat the noise, wrapping round 360
        pad = np.concatenate([prof[-12:], prof, prof[:12]])
        prof = cv2.GaussianBlur(pad, (0, 0), sigmaX=4, sigmaY=4)[12:-12]
        drop = prof[:, :-8] - prof[:, 8:]
        k = drop.argmax(axis=1)
        noise = 1.48 * np.median(np.abs(drop - np.median(drop, axis=1, keepdims=True)), axis=1)
        good = clean & (drop[np.arange(len(k)), k] > 4 * noise) & (k > 2) & (k < drop.shape[1] - 3)
        if good.sum() < 90:
            raise StackError("the edge of the dark side can't be seen (expose longer, or the "
                             "sky is too bright)")
        rr = rad[k + 4][good]
        aa = ang[:, 0][good]
        cx, cy, r = robust_circle(np.c_[cx + rr * np.cos(aa), cy + rr * np.sin(aa)], 2.5)
    return cx, cy, r


def dark_edge_guess(lum, sky, top):
    """Rough Moon circle from the edge of the dark side alone. That edge is
    faint, but every point of it gets darker straight away from one centre."""
    k = max(1, round(max(lum.shape) / 900))
    small = cv2.resize(lum, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    small = blur3(small, 1.5)
    h, w = small.shape
    bright = cv2.dilate((small > sky + 0.5 * (top - sky)).astype(np.uint8),
                        np.ones((3, 3), np.uint8), iterations=max(3, w // 90))
    # Brightness steps relative to the local level, so glare doesn't win
    level = np.log(np.maximum(small - sky, 0) + 0.02 * (top - sky))
    gx, gy = cv2.Sobel(level, cv2.CV_32F, 1, 0), cv2.Sobel(level, cv2.CV_32F, 0, 1)
    size = np.hypot(gx, gy)
    size[bright > 0] = 0
    size[:4], size[-4:], size[:, :4], size[:, -4:] = 0, 0, 0, 0
    keep = size > np.percentile(size[size > 0], 97)
    yy, xx = np.nonzero(keep)
    pts = np.c_[xx, yy].astype(np.float64)
    way = np.c_[gx[keep], gy[keep]] / size[keep][:, None]      # towards the centre
    rng = np.random.default_rng(1)
    # The lit part has to lie inside the circle too
    ly, lx = np.nonzero(small[::4, ::4] > sky + 0.9 * (top - sky))
    lit = np.c_[lx, ly] * 4.0
    best, best_n = None, 0
    for _ in range(4000):
        i, j = rng.choice(len(pts), 2, replace=False)
        # Two edge points and their directions meet at the centre
        A = np.c_[way[i], -way[j]]
        if abs(np.linalg.det(A)) < 0.2:
            continue
        ti, tj = np.linalg.solve(A, pts[j] - pts[i])
        rad = (ti + tj) / 2
        if not (0.05 * w < rad < 3 * w) or abs(ti - tj) > 0.1 * rad:
            continue
        c = pts[i] + way[i] * rad
        d = c - pts
        dist = np.hypot(d[:, 0], d[:, 1])
        ok = (np.abs(dist - rad) < 0.012 * rad + 1) & ((d * way).sum(1) > 0.9 * dist)
        n = int(ok.sum())
        if n > best_n and (np.hypot(*(lit - c).T) < 1.12 * rad).mean() > 0.95:
            best, best_n = ok, n
    if best is None or best_n < 60:
        raise StackError("the edge of the dark side can't be seen (expose longer, or the "
                         "sky is too bright)")
    x, y, rad = robust_circle(pts[best], 2.0)
    return (x + 0.5) * k - 0.5, (y + 0.5) * k - 0.5, rad * k


def blur3(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def robust_circle(pts, tolerance):
    """RANSAC, then a least-squares fit of the points that agree."""
    rng = np.random.default_rng(1)
    best, best_n = None, 0
    for _ in range(400):
        x, y, r = fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if not 40 < r < 1e5:
            continue
        ok = np.abs(np.hypot(pts[:, 0] - x, pts[:, 1] - y) - r) < tolerance
        if ok.sum() > best_n:
            best, best_n = ok, int(ok.sum())
    if best is None or best_n < 0.4 * len(pts):
        raise StackError("the Moon's edge is not a clean circle")
    return fit_circle(pts[best])


class EarthshineStacker(MoonStacker):
    """Aligns on the dark side. The blown-out crescent is ignored."""
    stem = "Earthshine"
    min_match, min_patches, use_local = 0.2, 12, False
    patch_share, search = 5, 14
    no_match = "the dark side is too faint or blurred to match"

    def _inspect(self, fr):
        img, meta = read_image(fr.path, self.calibration)
        burnt = meta.pop("burnt", None)
        fr.header, fr.shape = meta, img.shape[1:]
        fr.time = str(meta["DATE-OBS"])
        fr.exposure = float(meta.get("EXPTIME", meta.get("EXPOSURE", 0)) or 0)
        lum = luminance(img)
        x, y, r = find_dark_moon(lum)
        h, w = lum.shape
        half = int(math.ceil(r * CROP))
        x0, y0 = max(0, int(x) - half), max(0, int(y) - half)
        x1, y1 = min(w, int(x) + half + 1), min(h, int(y) + half + 1)

        # Bright = the crescent and the glare around it. It also tells which way
        # the Sun is, so the sky can be measured on the other side.
        rough_sky = float(np.median(lum[::9, ::9]))
        glow = blur3(lum, 2.0)
        top = float(np.percentile(glow, 99.95))
        yy, xx = np.nonzero(glow[::4, ::4] > rough_sky + 0.6 * (top - rough_sky))
        sun = np.array([xx.mean() * 4 - x, yy.mean() * 4 - y])
        sun /= max(np.hypot(*sun), 1e-6)
        yy, xx = np.ogrid[:h, :w]
        dist = np.hypot(xx - x, yy - y)
        side = (xx - x) * sun[0] + (yy - y) * sun[1]
        away = (dist > r * 1.06) & (dist < r * 1.5) & (side < -0.2 * r)
        if away.sum() < 500:
            away = dist > r * 1.06
        if away.sum() < 500:
            raise StackError("no sky visible beside the dark side")
        fr.sky = np.median(img[:, away][:, ::7], axis=1)
        dark = (dist < r * 0.9) & (side < 0.1 * r)
        fr.level = np.array([np.median(c[dark]) for c in img]) - fr.sky
        grain = lum[away][::7]
        grain = 1.48 * float(np.median(np.abs(grain - np.median(grain))))
        if luminance(fr.level[:, None])[0] < max(0.1 * grain, 1e-5) or (fr.level <= 0).any():
            raise StackError("the dark side is too faint (expose longer or raise the ISO)")

        fr.origin = (x0, y0)
        fr.centre, fr.radius = (x - x0, y - y0), r
        green = 1 if len(img) == 3 else 0
        fr.header["clip"] = float((top - fr.sky[green]) / fr.level[green])
        img = img[:, y0:y1, x0:x1]
        self._store(fr, img)
        cut = (luminance(img) - fr.sky[green]) / fr.level[green]

        fr.presharp = float((self._features(cut, fr.centre, r) ** 2).mean())


    def _features(self, lum, centre, radius=None):
        """Dark-side surface detail only: crescent, glare and limb masked out,
        smooth glare removed, noise softened. Input has the dark side at 1."""
        r = radius or self.radius
        k = r / 700.0
        # Only the square around the disc matters. It starts at a multiple of 4,
        # to suit the quarter-size blur below.
        out = np.zeros(lum.shape, np.float32)
        reach = r * 0.95 + 25 * k
        x0, y0 = (max(0, int(c - reach)) // 4 * 4 for c in centre)
        x1, y1 = (int(c + reach) + 5 for c in centre)
        lum = lum[y0:y1, x0:x1]
        h, w = lum.shape
        yy, xx = np.ogrid[:h, :w]
        inside = np.hypot(xx - (centre[0] - x0), yy - (centre[1] - y0)) < r * 0.95
        calm = (blur3(lum, 2.0 * k) <= 2.5).astype(np.uint8)
        far = cv2.distanceTransform(calm, cv2.DIST_L2, 5) > max(2, int(r * 0.035))
        mask = (inside & far).astype(np.float32)
        lum = lum * mask

        def soft(sigma):
            return blur3(lum, sigma) / np.maximum(blur3(mask, sigma), 0.02)

        def broad(i):       # a wide blur, done at quarter size for speed
            small = cv2.resize(i, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            return blur3(small, 7.5 * k)
        glare = cv2.resize(broad(lum) / np.maximum(broad(mask), 0.02), (w, h),
                           interpolation=cv2.INTER_LINEAR)
        taper = np.clip(blur3(mask, 6 * k) * 2 - 1, 0, 1)
        out[y0:y1, x0:x1] = (soft(2.5 * k) - glare) * taper
        return out

    def _measure_colour_shift(self, good):
        # Too noisy to measure at this brightness
        self.colour_shift = np.zeros((len(good[0].sky), 2), np.float32)

    def _output_scale(self, mean, face, area):
        # Kept for the blend: linear light, dark side at 1, and where the Moon is
        self.linear = mean.astype(np.float32)
        self.place = (self.mid - area[0], self.mid - area[1])
        green = luminance(self.linear)
        dark = np.median(green[face & (green < 2.5)])
        return 0.25 / max(float(dark), 1e-9)

    # -- blend ---------------------------------------------------------------

    def blend(self, crescent, glow):
        """Joins the earthshine stack with a normal stack of the crescent."""
        lit, colour = crescent
        earth = self.linear.copy()
        strongest = earth.max(axis=0)       # the first channel to clip decides
        if colour is not None and len(earth) == 3:
            # Same white balance as the crescent, so earthshine keeps its tint
            mine = self.reference.level / self.reference.level[1]
            earth *= (mine / colour)[:, None, None].astype(np.float32)
        if len(lit) != len(earth):
            raise StackError("One stack is colour and the other is mono.")
        _, h, w = earth.shape
        green = luminance(earth)
        # (dark side at 1 from here on)
        unit = float(np.median(green[disc_mask(green.shape, self.place, self.radius)
                                     & (green < 2.5)]))
        green, strongest, earth = green / unit, strongest / unit, earth / unit
        # Known exactly from the stacking, so it is not measured again
        (x, y), r = self.place, self.radius
        clip = min(f.header["clip"] for f in self.usable())
        blown = blur3(green, 1.5) > 0.7 * clip

        lx, ly, lr = find_moon(luminance(lit))
        # Same scope, minutes apart: the size is equal unless binning differs
        scale = lr / r if abs(lr / r - 1) > 0.015 else 1.0
        turn, cut = self._match_crescent(luminance(lit), (lx, ly), lr, blown, (x, y), r)
        a = math.radians(turn)
        c, si = math.cos(a) * scale, math.sin(a) * scale
        m = np.array([[c, -si, lx - c * x + si * y], [si, c, ly - si * x - c * y]])
        exact = self._match_dark_side(green, (x, y), r, luminance(lit), (lx, ly), lr, m)
        if exact is not None:
            m = exact
            turn = math.degrees(math.atan2(m[1, 0], m[0, 0]))
            self.log(f"Crescent stack turned by {-turn:.2f} degrees, matched on the faint "
                     "dark side in both stacks")
        else:
            self.log(f"Crescent stack turned by {-turn:.2f} degrees, matched on the crescent's "
                     "shape only. This can be off by a few degrees. An unsharpened, "
                     "unstretched stack of more crescent frames gives an exact match.")
        lit = np.stack([cv2.warpAffine(p, m, (w, h), flags=cv2.INTER_CUBIC |
                                       cv2.WARP_INVERSE_MAP) for p in lit])
        # Earthshine where it is not clipped, crescent where it is
        near = blur3(strongest, 1.5) / clip
        mix = np.clip((near - 0.4) / 0.3, 0, 1)
        mix = (mix * mix * (3 - 2 * mix)).astype(np.float32)
        # Bring the crescent to the earthshine's units, measured in the glare
        # and terminator that both stacks recorded properly
        faint = blur3(luminance(lit), 1.5)
        shared = (near > 0.2) & (near < 0.45) & (faint > 0.3 * cut)
        if exact is not None and shared.sum() > 500:
            gain = float(np.median(blur3(green, 1.5)[shared] / faint[shared]))
        else:
            gain = 0.7 * clip / cut
        # Resampling leaves a slight dip beside an edge this bright. A clipped
        # earthshine pixel is still a lower limit, so it fills that dip.
        light = earth * (1 - mix) + np.maximum(lit * gain, earth) * mix
        return self._tone(light, glow / 100.0, (x, y), r)

    def _match_dark_side(self, green, ec, er, lit, lc, lr, rough):
        """Even a crescent exposure holds a trace of earthshine once it is
        stacked. Matching that to the earthshine stack gives the exact turn and
        position. Returns None if the trace is too weak."""
        b = blur3(lit, 2.0)
        yy, xx = np.nonzero(b > 0.3 * b.max())
        sun = np.array([xx.mean() - lc[0], yy.mean() - lc[1]])
        sun /= max(np.hypot(*sun), 1e-6)
        yy, xx = np.ogrid[:lit.shape[0], :lit.shape[1]]
        dist = np.hypot(xx - lc[0], yy - lc[1])
        side = (xx - lc[0]) * sun[0] + (yy - lc[1]) * sun[1]
        level = float(np.median(lit[(dist < 0.9 * lr) & (side < -0.3 * lr)]))
        if level <= 0:
            return None
        size = 6.0 * er / 700
        # Keep clear of the line between the lit and dark sides: it is a far
        # stronger feature than the dark surface, but not at a fixed place
        grow = 2 * max(2, int(lr * 0.035)) + 1
        near_lit = cv2.dilate((blur3(lit, 4) > 5 * level).astype(np.uint8),
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
        mask = ((dist < 0.95 * lr) & (side < 0.35 * lr) & (near_lit == 0)).astype(np.float32)
        faint = np.maximum(lit / level, -20) * mask

        def soft(s):
            return blur3(faint, s) / np.maximum(blur3(mask, s), 0.02)
        taper = np.clip(blur3(mask, size) * 2 - 1, 0, 1)
        faint = ((soft(size) - soft(5 * size)) * taper).astype(np.float32)
        sharp = blur3(self._features(green, ec, er), size)

        a, b = unwrap(sharp, ec, er), unwrap(faint, lc, lr)
        corr = np.fft.irfft((np.conj(a) * b).sum(axis=1), n=N_ANGLE)
        angle = np.arange(N_ANGLE) * 360.0 / N_ANGLE
        turn, _ = rotation_between(a, b)
        away = np.abs((angle - turn + 180) % 360 - 180) > 8
        if corr.max() < 8 * corr[away].std() or corr.max() < 2 * corr[away].max():
            return None
        scale = math.hypot(rough[0, 0], rough[1, 0])
        c, s = math.cos(math.radians(turn)) * scale, math.sin(math.radians(turn)) * scale
        m = np.array([[c, -s, lc[0] - c * ec[0] + s * ec[1]],
                      [s, c, lc[1] - s * ec[0] - c * ec[1]]])
        if scale != 1.0:
            return m
        # The two circles can disagree by a few pixels, so refine the position too
        try:
            seen = (sharp != 0).astype(np.uint8)
            fine = cv2.warpAffine(faint, m, sharp.shape[::-1],
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            stop = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
            _, step = cv2.findTransformECC(sharp / sharp.std(), fine / fine.std(),
                                           np.eye(2, 3, dtype=np.float32),
                                           cv2.MOTION_EUCLIDEAN, stop, seen, 5)
        except cv2.error:
            return m
        moved = step[:, :2] @ np.array(ec) + step[:, 2] - np.array(ec)
        if np.hypot(*moved) > 0.02 * er or abs(math.degrees(math.asin(step[1, 0]))) > 2:
            return m
        return (np.vstack([m, [0, 0, 1]]) @ np.vstack([step, [0, 0, 1]]))[:2]

    def _match_crescent(self, lit, lc, lr, blown, ec, er):
        """Rotation between the stacks from the crescent's own shape: its
        thickness at every angle around the disc."""
        n = 1440

        def ring(img, centre, radius):
            return cv2.warpPolar(img, (400, n), centre, radius * 0.985,
                                 cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)
        area = np.arange(400, dtype=np.float32)
        want = ring(blown.astype(np.float32), ec, er)
        total = float((want * area).sum())
        have = ring(blur3(lit, 1.5), lc, lr)
        # Brightness level at which the crescent covers as much as was blown out
        order = np.argsort(have, axis=None)[::-1]
        cover = np.cumsum(np.broadcast_to(area, have.shape).ravel()[order])
        cut = float(have.ravel()[order[min(np.searchsorted(cover, total), len(order) - 1)]])
        noise = 1.48 * float(np.median(np.abs(have - np.median(have))))
        cut = max(cut, 4 * noise, 1e-5)
        shape = ((have > cut) * area).sum(1)
        want = (want * area).sum(1)
        corr = np.fft.irfft(np.conj(np.fft.rfft(want)) * np.fft.rfft(shape), n=n)
        k = int(np.argmax(corr))
        l, m, u = corr[k - 1], corr[k], corr[(k + 1) % n]
        sub = 0.5 * (l - u) / (l - 2 * m + u) if l - 2 * m + u else 0.0
        return ((k + sub) * 360.0 / n + 180) % 360 - 180, cut

    def _tone(self, light, glow, centre, radius):
        """The sunlit side is thousands of times brighter than the earthshine, so
        the two are brought to the screen separately and then joined."""
        weights = np.array([0.3, 0.6, 0.1] if len(light) == 3 else [1.0], np.float32)
        lum = np.maximum(np.tensordot(weights, light, 1), 0)
        floor = 0.25
        log = np.log(lum + floor)
        reach = max(4, int(radius * 0.05))
        base = guided(log, reach, 0.15)
        # At the limb and the crescent's edge the steps are huge. Following the
        # pixels themselves there avoids dark outlines.
        spread = cv2.blur(log * log, (2 * reach + 1,) * 2) - cv2.blur(log, (2 * reach + 1,) * 2) ** 2
        edge = np.clip((np.sqrt(np.maximum(spread, 0)) - 0.4) / 0.5, 0, 1)
        base = base * (1 - edge) + log * edge
        face = disc_mask(lum.shape, centre, radius * 0.98)
        dark = math.log(1 + floor)
        peak = max(float(np.percentile(log[face], 99.5)), dark + 1)
        # Only sky and earthshine are brightened. Whatever is brighter levels off
        # just above the earthshine, and lower outside the Moon, where it is glare.
        sky = math.log(max(glow * 0.12, 0.012))
        points = [math.log(floor), dark, dark + 1.5]
        steps = np.linspace(points[0] - 3, peak + 3, 1200)
        soft = max(1.0, 0.5 / (steps[1] - steps[0]))    # round off the corners

        def brighten(earthshine, most):
            curve = np.interp(steps, points, [sky, math.log(earthshine), math.log(most)])
            curve = cv2.GaussianBlur(curve[None], (0, 0), soft,
                                     borderType=cv2.BORDER_REPLICATE)[0]
            return np.exp(np.interp(base, steps, curve).astype(np.float32) + (log - base))
        yy, xx = np.ogrid[:lum.shape[0], :lum.shape[1]]
        dist = np.hypot(xx - centre[0], yy - centre[1]) / radius
        # The real edge is not a perfect circle. Beside dark sky the switch sits a
        # little outside it, so no rim is dimmed. Where sunlight reaches the edge
        # it sits a little inside, so glare leaves no grey outline there.
        polar = cv2.warpPolar(lum, (110, 720), centre, radius * 1.1,
                              cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)
        lit = 0.92 * np.sqrt(polar[:, 94:98].mean(axis=1) / math.exp(peak))
        sunny = np.clip((lit - 1.2 * glow) / (0.5 * glow), 0, 1)
        clear = np.clip(1.5 - polar[:, 103:107].mean(axis=1) * 2, 0, 1)
        start = np.float32(1 + 0.015 * clear - 0.02 * sunny)
        start = cv2.GaussianBlur(np.tile(start, 3)[None], (0, 0), 3)[0, 720:1440]
        turn = np.degrees(np.arctan2(yy - centre[1], xx - centre[0])) % 360
        outside = np.clip((dist - start[(turn * 2).astype(int) % 720]) / 0.006, 0, 1)
        outside = outside.astype(np.float32)
        dim = (brighten(glow, glow * 1.1) * (1 - outside)
               + brighten(glow * 0.35, glow * 0.45) * outside)
        # The sunlit part is shown the way a normal photo shows it
        sunlit = 0.92 * np.sqrt(lum / math.exp(peak))
        new = np.cbrt(dim ** 3 + sunlit ** 3)
        ratio = light / np.maximum(lum, 0.15)[None]
        # Colour fades out where there is too little light to know it
        trust = np.clip(blur3(lum, 2) / 0.5, 0, 1)
        # and on the sunlit limb, where a refractor leaves a violet fringe
        rim = np.clip((dist - 0.95) / 0.03, 0, 1)
        trust = (trust * (1 - rim * np.clip((blur3(light.max(axis=0), 3) - 1.5) / 2, 0, 1)))[None].astype(np.float32)
        out = new[None] * (1 + (np.clip(ratio, 0, 3) - 1) * trust)
        return np.clip(out, 0, 1).astype(np.float32)

    def save_blend(self, crescent, glow, out_dir):
        image = self.blend(crescent, glow)
        path = self._new_path(out_dir, "Earthshine_blend")
        head = fits.Header()
        for key in ("INSTRUME", "TELESCOP", "XPIXSZ", "YPIXSZ", "FOCALLEN", "DATE-OBS"):
            if key in self.reference.header:
                head[key] = self.reference.header[key]
        head["ROWORDER"] = "BOTTOM-UP"
        head["HISTORY"] = f"Moon_AltAz_Stacker {VERSION}: earthshine and crescent stacks blended"
        fits.PrimaryHDU(image if len(image) == 3 else image[0], head).writeto(path)
        return path


def guided(img, reach, eps):
    """Edge-preserving smoothing (guided filter), so the limb gets no halo."""
    box = lambda i: cv2.blur(i, (2 * reach + 1, 2 * reach + 1))
    img = img.astype(np.float32)
    mean = box(img)
    var = np.maximum(box(img * img) - mean * mean, 0)
    a = var / (var + eps)
    return box(a) * img + box(mean * (1 - a))


def read_crescent(path):
    """A finished stack of the crescent, and its white balance if known."""
    img, _ = read_image(Path(path))
    img = img - np.median(img[:, ::9, ::9], axis=(1, 2))[:, None, None]
    colour = None
    if Path(path).suffix.lower() in FITS_EXT:
        head = fits.getheader(path)
        if "MOONCOL1" in head:
            colour = np.array([head[f"MOONCOL{k}"] for k in (1, 2, 3)])
    try:
        find_moon(luminance(img))
    except StackError as e:
        raise StackError(f"The crescent stack can't be used: {e}")
    return img, colour


def siril_quote(value):
    value = str(value)
    return f'"{value}"' if any(ch.isspace() for ch in value) else value


def show_in_siril(siril, path):
    siril.cmd("cd", siril_quote(path.parent))
    siril.cmd("load", siril_quote(path.name))
    try:
        if not siril.is_headless():  # Siril without a window never answers this
            from sirilpy.enums import STFType
            siril.set_siril_stf(STFType.LINEAR_DISPLAY)
    except Exception:
        pass      # display mode only, the image is loaded either way


# --------------------------------------------------------------------------
# Two pictures as matching layers, for editing in another program
# --------------------------------------------------------------------------

class PairAligner(EarthshineStacker):
    """Turns, moves and resizes the second picture so that its Moon sits exactly
    on the Moon of the first. From one night to the next the Moon also tips a
    little (libration), which shifts craters while the edge stays round. Then the
    second picture is turned like a globe. Brightness and colour are not touched."""
    search = 14
    tip = 15.0          # largest tip between two nights that is tried, in degrees

    def __init__(self, first, second, log=print, progress=lambda msg, f: None, cancel=None):
        super().__init__([Path(first).parent], log=log, progress=progress, cancel=cancel)
        self.paths = [Path(first), Path(second)]
        if self.paths[0] == self.paths[1]:
            raise StackError("Choose two different pictures.")

    def run(self, out_dir=None):
        """Saves both pictures and returns the two paths."""
        if any(p.suffix.lower() in RAW_EXT for p in self.paths):
            s.ensure_installed("rawpy")
        pictures = self._map(self._read, self.paths, "Reading pictures", 0.0, 0.2, 2)
        circles = self._map(self._circles, zip(self.paths, pictures), "Finding the Moon",
                            0.2, 0.5, 2)
        self.progress("Matching the Moon's surface", 0.55)
        cv2.setNumThreads(-1)       # one picture at a time from here on
        matrix = self._match(pictures, circles)
        self._stop_if_cancelled()
        self.progress("Moving the second picture", 0.8)
        first, second = pictures
        second = self._move(second, matrix, first.shape[1:])
        if len(first) != len(second):       # an editor wants both layers alike
            first, second = (np.repeat(p, 3, axis=0) if len(p) == 1 else p
                             for p in (first, second))
        self._stop_if_cancelled()
        self.progress("Saving", 0.9)
        out = Path(out_dir) if out_dir else self.paths[0].parent / "Moon layers"
        out.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            tail = f"_{n}" if n > 1 else ""
            saved = [out / f"{p.stem}_layer{k}{tail}.tif" for k, p in enumerate(self.paths, 1)]
            if not any(p.exists() for p in saved):
                break
            n += 1
        for path, source, image in zip(saved, self.paths, (first, second)):
            if (image > 1.0001).mean() > 1e-5:
                self.log(f"{source.name} has parts brighter than white. They are saved as white.")
            write_tiff(path, image, colour_profile(source, len(image)))
        return saved

    def _stop_if_cancelled(self):
        if self.cancel.is_set():
            raise Cancelled()

    @staticmethod
    def _read(path):
        try:
            return read_picture(path)
        except StackError as e:
            raise StackError(f"{path.name}: {e}")

    @staticmethod
    def _circles(item):
        """Where the Moon may be: from its bright edge, and from the edge of its
        dark side. Which of the two is right shows when the surfaces match."""
        path, picture = item
        lum, found = luminance(picture), []
        for find in (find_moon, find_dark_moon):
            try:
                found.append(find(lum))
            except StackError:
                found.append(None)
        if not any(found):
            raise StackError(f"{path.name}: no Moon with a clear edge found. The whole Moon "
                             "has to be in the picture.")
        return found

    # -- matching --------------------------------------------------------------

    def _match(self, pictures, circles):
        """How places in the first picture become places in the second: a matrix,
        or a function where the Moon has tipped between the two."""
        lums = [luminance(p) for p in pictures]
        tries, done, flat = [], {}, None

        def surface(k, circle, size):
            key = k, circle, size, self.radius
            if key not in done:
                done[key] = self._surface(self._on_canvas(lums[k], circle), size)
            return done[key]
        for a in filter(None, circles[0]):
            for b in filter(None, circles[1]):
                self._set_canvas(a)
                for size in (1.5, 4.0, 7.0):
                    self._stop_if_cancelled()
                    turn, clear = self._turn(surface(0, a, size), surface(1, b, size))
                    if clear > 3:       # no doubt left, unless the patches disagree
                        flat = flat or self._refine(lums, a, b, turn, size)
                        if flat and flat[1] < 0.7:
                            self.log(flat[2])
                            return flat[0]
                    tries.append((clear, turn, size, a, b))
        tries.sort(key=lambda t: -t[0])
        for clear, turn, size, a, b in tries[:4]:
            if clear < 1.3:
                break
            self._stop_if_cancelled()
            flat = flat or self._refine(lums, a, b, turn, size)
            if flat:
                break
        if flat and flat[1] < 0.7:
            self.log(flat[2])
            return flat[0]
        self.progress("Matching the craters on a globe", 0.65)
        globe = self._match_globe(lums, circles)
        if globe and (not flat or globe[1] < 0.8 * flat[1]):
            self.log(globe[2])
            return globe[0]
        if flat:
            self.log(flat[2])
            return flat[0]
        return self._match_shape(lums, circles)

    def _set_canvas(self, circle):
        self.radius = float(min(circle[2], 900.0))
        self.size = 2 * int(math.ceil(self.radius * 1.1)) + 1
        self.mid = (self.size - 1) / 2.0
        self.patch = int(self.radius / self.patch_share) // 2 * 2
        cells = int(self.radius * 0.95 // (self.patch / 2))
        self.grid = self.mid + (self.patch / 2) * np.arange(-cells, cells + 1)

    def _place(self, circle, turn=0.0):
        """Canvas -> picture, with the Moon centred, upright and at canvas size."""
        x, y, r = circle
        c = math.cos(math.radians(turn)) * r / self.radius
        si = math.sin(math.radians(turn)) * r / self.radius
        m = self.mid
        return np.array([[c, -si, x - c * m + si * m], [si, c, y - si * m - c * m], [0, 0, 1]])

    def _on_canvas(self, lum, circle, matrix=None):
        matrix = self._place(circle) if matrix is None else matrix
        return cv2.warpAffine(shrink_blur(lum, matrix), matrix[:2], (self.size, self.size),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def _surface(self, lum, size):
        """Surface detail, evened out so that sunlit and earthlit ground, a long
        and a short exposure, or a stretched and a plain picture look alike."""
        size = size * self.radius / 700
        yy, xx = np.ogrid[:self.size, :self.size]
        inside = np.hypot(xx - self.mid, yy - self.mid) < self.radius * 0.95
        # Blown-out ground has no detail, only a misleading edge
        top = float(np.percentile(lum[inside], 99.9))
        flat = (blur3(lum, 1.5) > 0.97 * top).astype(np.uint8)
        if flat[inside].mean() > 0.01:
            grow = 2 * max(2, int(self.radius * 0.03)) + 1
            flat = cv2.dilate(flat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
            inside &= flat == 0
        mask = inside.astype(np.float32)
        lum = lum * mask

        def soft(img, sigma):
            return wide_blur(img, sigma) / np.maximum(wide_blur(mask, sigma), 0.02)
        detail = (soft(lum, size) - soft(lum, 5 * size)) * mask
        power = np.sqrt(np.maximum(soft(detail ** 2, 8 * size), 0))
        even = detail / (power + 1e-5 * float(power.max()) + 1e-12)
        taper = np.clip(wide_blur(mask, 2 * size) * 2 - 1, 0, 1)
        return (np.clip(even, -3, 3) * taper).astype(np.float32)

    def _turn(self, one, two):
        """Angle between two surfaces, and how clearly it beats any other angle."""
        a, b = (unwrap(i, (self.mid, self.mid), self.radius) for i in (one, two))
        turn, _ = rotation_between(a, b)
        corr = np.fft.irfft((np.conj(a) * b).sum(axis=1), n=N_ANGLE)
        angle = np.arange(N_ANGLE) * 360.0 / N_ANGLE
        away = np.abs((angle - turn + 180) % 360 - 180) > 8
        return turn, float(corr.max() / max(corr[away].max(), 1e-12))

    def _refine(self, lums, a, b, turn, size):
        """Fits shift, turn and size to surface patches all over the disc.
        Returns None if the patches don't agree with each other."""
        self._set_canvas(a)
        one = self._on_canvas(lums[0], a)
        self.ref_band = bandpass(self._surface(one, size), 1.0, 12.0)
        matrix = self._place(b, turn)
        for _ in range(4):
            d, conf = self._patch_shifts(self._surface(self._on_canvas(lums[1], b, matrix), size))
            if (conf > 0).sum() < self.min_patches:
                return None
            matrix = matrix @ self._fit_similarity(d, conf)
        d, conf = self._patch_shifts(self._surface(self._on_canvas(lums[1], b, matrix), size))
        ok = conf > 0
        if ok.sum() < self.min_patches:
            return None
        zoom = a[2] / self.radius
        off = np.hypot(d[ok, 0], d[ok, 1])
        if (off < 4).mean() < 0.6 or np.median(off) > 3:
            return None
        full = matrix @ np.linalg.inv(self._place(a))
        angle = math.degrees(math.atan2(full[1, 0], full[0, 0]))
        grown = 1 / math.hypot(full[0, 0], full[1, 0])
        return full, float(np.median(off)), (
            f"Second picture turned by {-angle:.2f} degrees and resized to {grown * 100:.1f}%. "
            f"Matched on {ok.sum()} surface patches, typically within "
            f"{np.median(off) * zoom:.1f} px.")

    # -- the Moon as a globe ---------------------------------------------------

    def _match_globe(self, lums, circles):
        """Finds how the Moon has turned and tipped between two nights."""
        best = None
        for a in filter(None, circles[0]):
            self._set_canvas(a)
            one = self._on_canvas(lums[0], a)
            for b in filter(None, circles[1]):
                self._stop_if_cancelled()
                two = self._on_canvas(lums[1], b)
                for score, spin in self._search_globe(self._surface(one, 9.0),
                                                      self._surface(two, 9.0)):
                    if best is None or score > best[0]:
                        best = score, spin, a, b
        _, spin, a, b = best
        self._set_canvas(a)
        one = self._on_canvas(lums[0], a)
        # spin, then where the second Moon is and its size, in the second picture
        start = np.array([*cv2.Rodrigues(spin)[0].ravel(), *b])
        fit, middle = start, (self.mid, self.mid, self.radius)
        soft = shrink_blur(lums[1], self._place(b))
        found = None
        for size in (6.0, 3.0, 1.5):
            self.ref_band = bandpass(self._surface(one, size), 1.0, 12.0)
            trial, local = fit, None
            for step in range(5):
                self._stop_if_cancelled()
                x, y = self._coords(None)
                if step == 4:       # small leftovers, such as a circle that is slightly off
                    local = self._leftover(d, conf)
                    f = self._upsample(local)
                    x, y = x + f[..., 0], y + f[..., 1]
                mx, my = globe_map(x, y, middle, trial)
                d, conf = self._patch_shifts(self._surface(
                    cv2.remap(soft, mx, my, cv2.INTER_LINEAR), size))
                ok = conf > 0
                if ok.sum() < self.min_patches:
                    break
                if step < 3:
                    trial = self._fit_globe(d, conf, middle, trial, start)
            else:
                off = np.hypot(d[ok, 0], d[ok, 1])
                if (off < 4).mean() >= 0.6 and np.median(off) < 3:
                    fit, found = trial, (trial, local, int(ok.sum()), float(np.median(off)))
        if not found:
            return None
        fit, local, count, off = found
        zoom = a[2] / self.radius
        spin = cv2.Rodrigues(fit[:3])[0]
        tipped = math.degrees(math.acos(min(1.0, spin[2, 2])))
        turn = math.degrees(math.atan2(spin[1, 0] - spin[0, 1], spin[0, 0] + spin[1, 1]))
        grid, radius = self.grid, self.radius

        def place(x, y):
            u, v = (x - a[0]) / zoom + self.mid, (y - a[1]) / zoom + self.mid
            first, step = np.float32(grid[0]), np.float32(grid[1] - grid[0])
            f = cv2.remap(local, np.float32((u - first) / step), np.float32((v - first) / step),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            return globe_map(u + f[..., 0], v + f[..., 1], (self.mid, self.mid, radius), fit)
        place.scale = fit[5] / a[2]
        strip = a[2] * (1 - math.cos(math.radians(tipped)))
        return place, off, (
            f"The Moon had tipped by {tipped:.1f} degrees between the pictures, so the second one "
            f"was turned like a globe, by {-turn:.2f} degrees in the picture, and resized to "
            f"{100 / place.scale:.1f}%. Matched on {count} surface patches, typically within "
            f"{off * zoom:.1f} px." + (
                f" On one side, a strip of up to {strip:.0f} px along the edge was out of sight in "
                "the second picture. Its last visible pixels are stretched to fill that."
                if strip > 1 else ""))

    def _search_globe(self, one, two):
        """Tries every tip and turn on small copies. Gives the best few."""
        r, n = 110.0, 512
        half = int(r * 1.05)
        size = 2 * half + 1
        shift = half - self.mid * r / self.radius
        m = np.array([[r / self.radius, 0, shift], [0, r / self.radius, shift]])
        one, two = (cv2.warpAffine(i, m, (size, size), flags=cv2.INTER_AREA) for i in (one, two))
        x, y = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
        centre = (float(half), float(half))
        rings = np.sqrt(np.linspace(0.02, 1, 96, dtype=np.float32))

        def polar(i):
            p = cv2.warpPolar(i, (96, n), centre, r * 0.93, cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR)
            p = p * rings
            return np.fft.rfft(p / (np.linalg.norm(p) + 1e-9), axis=0)
        want = np.conj(polar(one))

        def score(tx, ty):
            tilt = cv2.Rodrigues(np.radians([tx, ty, 0.0]))[0]
            spin = [*cv2.Rodrigues(tilt)[0].ravel(), half, half, r]
            mx, my = globe_map(x, y, (half, half, r), spin)
            corr = np.fft.irfft((want * polar(cv2.remap(two, mx, my, cv2.INTER_LINEAR))).sum(1), n=n)
            k = int(np.argmax(corr))
            turn = cv2.Rodrigues(np.array([0, 0, 2 * math.pi * k / n]))[0]
            return float(corr[k]), tx, ty, tilt @ turn
        steps = np.arange(-self.tip, self.tip + 0.1, 1.5)
        rough = sorted((score(tx, ty) for tx in steps for ty in steps
                        if math.hypot(tx, ty) <= self.tip), key=lambda s: -s[0])
        fine = [score(rough[0][1] + i, rough[0][2] + j)
                for i in (-1, -0.5, 0, 0.5, 1) for j in (-1, -0.5, 0, 0.5, 1)]
        best = max(fine, key=lambda s: s[0])
        return [(best[0], best[3])]

    def _fit_globe(self, d, conf, middle, now, start):
        """Spin, position and size that put all matched patches in place."""
        gx, gy = np.meshgrid(self.grid, self.grid)
        ok = conf > 0
        x, y, w = gx[ok], gy[ok], conf[ok].astype(np.float64)
        goal = np.stack(globe_map(x + d[ok, 0], y + d[ok, 1], middle, now))
        unit = now[5] / self.radius
        # The edge is known to a few pixels, so position and size may not wander off
        loose = np.array([3.0, 3.0, 2.0]) * unit
        small = np.array([1e-4] * 3 + [0.05 * unit] * 3)
        rob, p = np.ones(len(x)), np.array(now, np.float64)
        for _ in range(12):
            here = np.stack(globe_map(x, y, middle, p))
            miss = goal - here
            dist = np.hypot(*miss) / unit
            sigma = max(1.5 * np.median(dist), 0.15)
            rob = np.sqrt(w / (1 + (dist / (2 * sigma)) ** 2))
            rows = []
            for k in range(6):
                q = p.copy()
                q[k] += small[k]
                rows.append(((np.stack(globe_map(x, y, middle, q)) - here) * rob / small[k]).ravel())
            pull = np.zeros((3, 6))
            pull[:, 3:] = np.diag(1 / loose)
            A = np.vstack([np.stack(rows, 1) / unit, pull])
            b = np.r_[(miss * rob).ravel() / unit, (start[3:] - p[3:]) / loose]
            step = np.linalg.lstsq(A, b, rcond=None)[0]
            p = p + step
            if np.abs(step[:3]).max() < 1e-6:
                break
        return p

    @staticmethod
    def _leftover(d, conf):
        """The shifts that remain, smoothed over neighbouring patches."""
        conf = np.where(np.hypot(d[..., 0], d[..., 1]) > 6, 0, conf).astype(np.float32)
        total = cv2.GaussianBlur(conf, (0, 0), 1.2)
        return np.dstack([cv2.GaussianBlur(d[..., k] * conf, (0, 0), 1.2) / (total + 0.1)
                          for k in (0, 1)]).astype(np.float32)

    def _match_shape(self, lums, circles):
        """Last resort for an overexposed crescent and a normal one that shows no
        dark side at all: the shape of the lit part."""
        for k in (0, 1):
            dark, bright = circles[k][1], circles[1 - k][0]
            if not dark or not bright:
                continue
            (x, y, r), (lx, ly, lr) = dark, bright
            lum = blur3(lums[k], 1.5)
            sky, top = float(np.median(lum[::9, ::9])), float(np.percentile(lum, 99.95))
            blown = lum > sky + 0.7 * (top - sky)
            other = lums[1 - k] - float(np.median(lums[1 - k][::9, ::9]))
            face = other[disc_mask(other.shape, (lx, ly), lr * 0.95)]
            unlit = (face < 0.03 * np.percentile(face, 99)).mean()
            if blown.sum() < 500 or unlit < 0.3:
                continue
            turn, _ = self._match_crescent(other, (lx, ly), lr, blown, (x, y), r)
            scale = lr / r if abs(lr / r - 1) > 0.015 else 1.0
            c, si = math.cos(math.radians(turn)) * scale, math.sin(math.radians(turn)) * scale
            m = np.array([[c, -si, lx - c * x + si * y], [si, c, ly - si * x - c * y], [0, 0, 1]])
            self.log("CHECK THIS ONE: the pictures share no visible surface, so they were matched "
                     "on the crescent's shape only. The turn can be off by a few degrees.")
            return m if k == 0 else np.linalg.inv(m)
        raise StackError("The two pictures could not be matched. Both need to show some of the "
                         "same surface and not be mirrored.")

    def _move(self, picture, how, shape):
        h, w = shape
        if callable(how):
            x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            x, y = how(x, y)
            matrix = np.diag([how.scale, how.scale, 1.0])

            def move(p):
                return cv2.remap(p, x, y, cv2.INTER_LANCZOS4)
        else:
            matrix = how

            def move(p):
                return cv2.warpAffine(p, how[:2], (w, h),
                                      flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP)
        return np.stack([np.clip(move(shrink_blur(p, matrix)), 0, None) for p in picture])


def globe_map(x, y, circle, fit):
    """Where the ground at (x, y) on one Moon is on another Moon that has turned
    and tipped. fit = three turning angles, then centre and radius there."""
    cx, cy, r = circle
    u, v = (x - cx) / r, (y - cy) / r
    out = np.sqrt(u * u + v * v)
    far = np.maximum(out, 1)
    u, v = u / far, v / far
    z = np.sqrt(np.maximum(1 - u * u - v * v, 0))
    m = cv2.Rodrigues(np.asarray(fit[:3], np.float64))[0].astype(np.float32)
    p = m[0, 0] * u + m[0, 1] * v + m[0, 2] * z
    q = m[1, 0] * u + m[1, 1] * v + m[1, 2] * z
    front = m[2, 0] * u + m[2, 1] * v + m[2, 2] * z
    # Ground behind the edge takes the last visible ground. In the outermost 1.5% the
    # map eases over to the distance from the edge, so both edges fade out alike.
    size = np.maximum(np.sqrt(p * p + q * q), 1e-6)
    ground = np.where(front < 0, 0.994, np.minimum(size, 0.994))
    ease = np.clip((out - 0.985) / 0.013, 0, 1)
    ease = ease * ease * (3 - 2 * ease)
    want = ground * (1 - ease) + out * ease
    p, q = p / size * want, q / size * want
    return ((fit[3] + fit[5] * p).astype(np.float32), (fit[4] + fit[5] * q).astype(np.float32))


def shrink_blur(img, matrix):
    """Slight blur before a picture is made smaller, so fine detail doesn't
    turn into false patterns. Does nothing otherwise."""
    factor = math.hypot(matrix[0, 0], matrix[1, 0])
    return blur3(img, 0.5 * math.sqrt(factor ** 2 - 1)) if factor > 1.1 else img


def read_picture(path):
    """Any finished picture or single photo, as (channels, rows, columns) with
    the bottom row first."""
    if path.suffix.lower() not in PICTURE_EXT:
        return read_image(path)[0]
    data = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR)
    if data is None:
        raise StackError("could not read this picture")
    img = data.astype(np.float32) / np.float32(np.iinfo(data.dtype).max)
    img = img[None] if img.ndim == 2 else np.moveaxis(img[..., ::-1], -1, 0)
    return np.ascontiguousarray(img[:, ::-1])


def colour_profile(path, channels):
    """The colour profile inside a picture, so its copy looks the same."""
    data = b""
    try:
        if path.suffix.lower() in FITS_EXT:
            with fits.open(path) as hdus:
                if "ICCProfile" in hdus:
                    data = np.asarray(hdus["ICCProfile"].data).tobytes()
        elif path.suffix.lower() not in RAW_EXT:
            s.ensure_installed("pillow")
            from PIL import Image
            with Image.open(path) as im:
                data = im.info.get("icc_profile") or b""
    except Exception:
        return b""      # some scientific TIFFs can't be opened this way
    return data if data[16:20] == (b"RGB " if channels == 3 else b"GRAY") else b""


def write_tiff(path, image, profile=b""):
    """Plain 16-bit TIFF, which every photo editor opens."""
    pixels = np.moveaxis(image[:, ::-1], 0, -1)
    pixels = (np.clip(pixels, 0, 1) * 65535 + 0.5).astype("<u2")
    h, w, channels = pixels.shape
    extra = struct.pack(f"<{channels}H", *[16] * channels)
    bits_at, profile_at = 8, 8 + len(extra)
    pixels_at = (profile_at + len(profile) + 7) // 8 * 8
    size = pixels.nbytes
    tags = [(256, 4, 1, w), (257, 4, 1, h),
            (258, 3, channels, bits_at if channels == 3 else 16),
            (259, 3, 1, 1), (262, 3, 1, 2 if channels == 3 else 1),
            (273, 4, 1, pixels_at), (277, 3, 1, channels), (278, 4, 1, h),
            (279, 4, 1, size), (284, 3, 1, 1)]
    if profile:
        tags.append((34675, 7, len(profile), profile_at))
    with open(path, "wb") as fh:
        fh.write(struct.pack("<2sHI", b"II", 42, pixels_at + size))
        fh.write((extra + profile).ljust(pixels_at - 8, b"\0"))
        fh.write(pixels.tobytes())
        fh.write(struct.pack("<H", len(tags)))
        for tag in tags:
            fh.write(struct.pack("<HHII", *tag))
        fh.write(struct.pack("<I", 0))


# --------------------------------------------------------------------------
# Window
# --------------------------------------------------------------------------

BG_MAIN, BG_CARD, BG_INPUT = "#14151c", "#1b1d27", "#22242f"
BORDER, TEXT, MUTED = "#2c2f3c", "#e8e9ee", "#9a9db2"
ACCENT, ACCENT_ACTIVE, ACCENT_TEXT = "#2dd4c4", "#25b8ab", "#0b1220"
WARNING = "#e8a33d"
FONT = "Segoe UI"


def describe(options, engine):
    """What was switched on, for the result's FITS header."""
    on = [f"patches {v}%" if k == "patches" else k for k, v in options.items() if v]
    on += [k for k in ("darks", "flats") if getattr(engine, k)]
    return ", ".join(on) or "none"


def run_window(siril):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title(f"Moon Alt-Az Stacker {VERSION}")
    root.configure(background=BG_MAIN)
    root.minsize(980, min(790, root.winfo_screenheight() - 80))

    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", background=BG_CARD, foreground=TEXT, fieldbackground=BG_INPUT,
                 bordercolor=BORDER, font=(FONT, 10), borderwidth=0)
    st.configure("TScrollbar", background="#4a5064", troughcolor=BG_INPUT, arrowcolor=TEXT,
                 lightcolor="#4a5064", darkcolor="#4a5064", bordercolor=BG_INPUT)
    st.map("TScrollbar", background=[("disabled", BG_INPUT), ("active", ACCENT)],
           lightcolor=[("disabled", BG_INPUT)], darkcolor=[("disabled", BG_INPUT)],
           arrowcolor=[("disabled", BG_INPUT)])
    st.configure("Main.TFrame", background=BG_MAIN)
    st.configure("Header.TLabel", background=BG_MAIN, font=(FONT, 15, "bold"))
    st.configure("Sub.TLabel", background=BG_MAIN, foreground=MUTED)
    st.configure("Muted.TLabel", foreground=MUTED)
    st.configure("TLabelframe", background=BG_CARD, bordercolor=BORDER, relief="solid",
                 borderwidth=1)
    st.configure("TLabelframe.Label", background=BG_CARD, foreground=ACCENT,
                 font=(FONT, 9, "bold"))
    for w in ("TCheckbutton", "TRadiobutton"):
        st.configure(w, focuscolor=BG_CARD)
        st.map(w, background=[("active", BG_CARD)], foreground=[("disabled", MUTED)],
               indicatorcolor=[("selected", ACCENT), ("!selected", BG_INPUT)])
    st.configure("TButton", background=BG_INPUT, padding=(14, 7), focuscolor=BG_INPUT)
    st.map("TButton", background=[("disabled", BG_CARD), ("active", "#2a2d3d")],
           foreground=[("disabled", MUTED)])
    st.configure("Accent.TButton", background=ACCENT, foreground=ACCENT_TEXT,
                 focuscolor=ACCENT, font=(FONT, 10, "bold"))
    st.map("Accent.TButton", background=[("disabled", BG_INPUT), ("active", ACCENT_ACTIVE)],
           foreground=[("disabled", MUTED)])
    st.configure("TProgressbar", background=ACCENT, troughcolor=BG_INPUT, thickness=8)
    st.configure("Treeview", background=BG_INPUT, fieldbackground=BG_INPUT, rowheight=22)
    st.configure("Treeview.Heading", background=BG_CARD, foreground=MUTED)
    st.map("Treeview", background=[("selected", "#2f4a52")], foreground=[("selected", TEXT)])

    events = queue.Queue()
    state = {"engine": None, "busy": False, "cancel": threading.Event(),
             "manual": set(), "chosen": [], "closing": False,
             "pair_refresh": None}

    head = ttk.Frame(root, style="Main.TFrame", padding=(18, 14, 18, 6))
    head.pack(fill="x")
    ttk.Label(head, text="Moon Alt-Az Stacker", style="Header.TLabel").pack(anchor="w")
    ttk.Label(head, text="Removes field rotation, then stacks as many stills as you like.",
              style="Sub.TLabel").pack(anchor="w")

    # Packed before the body so a short window can never hide the buttons
    foot = ttk.Frame(root, style="Main.TFrame", padding=(18, 6, 18, 14))
    foot.pack(side="bottom", fill="x")
    body = ttk.Frame(root, style="Main.TFrame", padding=(18, 4))
    body.pack(fill="both", expand=True)
    left = ttk.Frame(body, style="Main.TFrame")
    left.pack(side="left", fill="y", padx=(0, 12))
    right = ttk.Frame(body, style="Main.TFrame")
    right.pack(side="left", fill="both", expand=True)

    # -- folders
    box = ttk.Labelframe(left, text="1. FOLDERS WITH MOON IMAGES", padding=10)
    box.pack(fill="x", pady=(0, 10))
    folders = tk.Listbox(box, height=3, width=46, background=BG_INPUT, foreground=TEXT,
                         selectbackground="#2f4a52", borderwidth=0, highlightthickness=0,
                         font=(FONT, 9))
    folders.pack(fill="x")
    row = ttk.Frame(box)
    row.pack(fill="x", pady=(8, 0))

    def add_folder():
        first = folders.get(0) if folders.size() else (siril.get_siril_wd() or "")
        path = filedialog.askdirectory(parent=root, initialdir=first,
                                       title="Folder with Moon images")
        if path and path not in folders.get(0, "end"):
            folders.insert("end", path)
            forget()

    def remove_folder():
        for i in reversed(folders.curselection()):
            folders.delete(i)
            forget()

    add_btn = ttk.Button(row, text="Add folder", command=add_folder)
    add_btn.pack(side="left")
    rem_btn = ttk.Button(row, text="Remove", command=remove_folder)
    rem_btn.pack(side="left", padx=8)

    # -- selection
    box = ttk.Labelframe(left, text="2. WHICH FRAMES TO STACK", padding=10)
    box.pack(fill="x", pady=(0, 10))
    mode = tk.StringVar(value="all")
    percent = tk.IntVar(value=50)
    ttk.Radiobutton(box, text="Use all frames", variable=mode, value="all",
                    command=lambda: refresh()).pack(anchor="w")
    row = ttk.Frame(box)
    row.pack(fill="x", pady=2)
    ttk.Radiobutton(row, text="Only the sharpest", variable=mode, value="best",
                    command=lambda: refresh()).pack(side="left")
    pct_label = ttk.Label(row, text="50%", width=5, anchor="e")

    def on_percent(v):
        percent.set(int(float(v)))
        pct_label.configure(text=f"{percent.get()}%")
        mode.set("best")
        refresh()

    slider = tk.Scale(row, from_=5, to=100, orient="horizontal", showvalue=False,
                      background=ACCENT, troughcolor=BG_INPUT, highlightthickness=0,
                      borderwidth=0, sliderlength=16, width=12, activebackground=ACCENT_ACTIVE)
    slider.set(50)
    slider.configure(command=on_percent)
    slider.pack(side="left", fill="x", expand=True, padx=8)
    pct_label.pack(side="left")
    ttk.Radiobutton(box, text="Pick by hand (click frames in the list)", variable=mode,
                    value="manual", command=lambda: refresh()).pack(anchor="w")
    count_label = ttk.Label(box, text="Analyse first to see the frames.", style="Muted.TLabel",
                            wraplength=340)
    count_label.pack(anchor="w", pady=(6, 0))

    # -- options
    box = ttk.Labelframe(left, text="OPTIONS", padding=10)
    box.pack(fill="x")
    opts = {}
    for key, text in (("weight", "Sharper areas count for more"),
                      ("local", "Correct seeing wobble patch by patch"),
                      ("reject", "Reject stray pixels"),
                      ("colour", "Line up red and blue with green"),
                      ("neutral", "Neutral Moon colour (removes the green tint)"),
                      ("crop", "Crop to a square around the Moon")):
        opts[key] = tk.BooleanVar(value=key != "crop")
        ttk.Checkbutton(box, text=text, variable=opts[key],
                        command=lambda: refresh()).pack(anchor="w")
    row = ttk.Frame(box)
    row.pack(fill="x")
    pick_on = tk.BooleanVar(value=False)
    ttk.Checkbutton(row, text="Use only the sharpest patches", variable=pick_on,
                    command=lambda: refresh()).pack(side="left")
    pick_label = ttk.Label(row, text="50%", width=5, anchor="e")

    def on_pick(v):
        pick_label.configure(text=f"{int(float(v))}%")
        pick_on.set(True)
        refresh()

    pick = tk.Scale(row, from_=5, to=95, orient="horizontal", showvalue=False,
                    background=ACCENT, troughcolor=BG_INPUT, highlightthickness=0,
                    borderwidth=0, sliderlength=16, width=12, activebackground=ACCENT_ACTIVE)
    pick.set(50)
    pick.configure(command=on_pick)
    pick.pack(side="left", fill="x", expand=True, padx=8)
    pick_label.pack(side="left")

    # -- darks and flats
    box = ttk.Labelframe(left, text="DARKS AND FLATS (OPTIONAL)", padding=10)
    box.pack(fill="x", pady=(10, 0))
    masters = {}

    def master_row(name, text):
        """A switch and a folder. The folder is remembered while switched off."""
        row = ttk.Frame(box)
        row.pack(fill="x", pady=1)
        on, path = tk.BooleanVar(value=False), tk.StringVar(value="")

        def choose():
            first = path.get() or (str(Path(folders.get(0)).parent) if folders.size() else "")
            found = filedialog.askdirectory(parent=root, initialdir=first,
                                            title=f"Folder with {name}")
            if found:
                path.set(found)
                label.configure(text=Path(found).name[-20:])
                on.set(True)
                forget()

        def switch():
            if on.get() and not path.get():
                on.set(False)
                choose()
            else:
                forget()
        check = ttk.Checkbutton(row, text=text, variable=on, command=switch, width=12)
        check.pack(side="left")
        btn = ttk.Button(row, text="Choose folder", command=choose, padding=(10, 3))
        btn.pack(side="left")
        label = ttk.Label(row, text="", style="Muted.TLabel")
        label.pack(side="left", padx=8)
        masters[name] = (on, path)
        return [check, btn]
    master_controls = master_row("darks", "Use darks") + master_row("flats", "Use flats")

    # -- charts, table, log
    box = chart_box = ttk.Labelframe(right, text="SHARPNESS SCORE AND ROTATION, FRAME BY FRAME",
                                     padding=10)
    box.pack(fill="both", expand=True, pady=(0, 10))
    box.columnconfigure(0, weight=1)
    box.rowconfigure(0, weight=1)
    chart = tk.Canvas(box, height=100, background=BG_INPUT, highlightthickness=0)
    chart.grid(row=0, column=0, sticky="nsew")
    advice = ttk.Label(box, text="", justify="left")
    advice.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
    advice.grid_remove()
    box.bind("<Configure>", lambda e: advice.configure(wraplength=max(e.width - 40, 200)))
    chart_down = ttk.Scrollbar(box, command=chart.yview)
    chart_down.grid(row=0, column=1, sticky="ns")

    def scroll_across(*args):
        chart.xview(*args)
        pin_axis()

    def pin_axis():
        """The titles and scale stay at the left edge while the dots scroll."""
        if chart.find_withtag("axis_back"):
            chart.move("axis", chart.canvasx(0) - chart.coords("axis_back")[0], 0)

    def on_wheel(event, across=False):
        step = -1 if event.num == 4 or event.delta > 0 else 1
        if across:
            scroll_across("scroll", step * 3, "units")
        else:
            chart.yview_scroll(step * 2, "units")
        return "break"

    chart_across = ttk.Scrollbar(box, orient="horizontal", command=scroll_across)
    chart.configure(yscrollcommand=chart_down.set, xscrollcommand=chart_across.set,
                    xscrollincrement=20, yscrollincrement=20)
    for wheel in ("MouseWheel", "Button-4", "Button-5"):
        chart.bind(f"<{wheel}>", on_wheel)
        chart.bind(f"<Shift-{wheel}>", lambda e: on_wheel(e, across=True))
    box = ttk.Labelframe(right, text="FRAMES", padding=10)
    box.pack(fill="both", expand=True, pady=(0, 10))
    cols = ("use", "name", "rot", "score", "detail", "note")
    table = ttk.Treeview(box, columns=cols, show="headings", height=3, selectmode="browse")
    for c, t, w, a in (("use", "Use", 45, "center"), ("name", "File", 210, "w"),
                       ("rot", "Rotation", 75, "e"), ("score", "Score", 60, "e"),
                       ("detail", "Detail", 65, "e"), ("note", "Note", 170, "w")):
        table.heading(c, text=t)
        table.column(c, width=w, anchor=a, stretch=c in ("name", "note"))
    bar = ttk.Scrollbar(box, command=table.yview)
    table.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    table.pack(fill="both", expand=True)
    table.tag_configure("off", foreground=MUTED)
    table.tag_configure("bad", foreground=WARNING)
    # -- earthshine
    box = earth_part = ttk.Labelframe(right, text="EARTHSHINE (OPTIONAL)", padding=10)
    earth = tk.BooleanVar(value=False)
    crescent_file = tk.StringVar(value="")
    earth_box = ttk.Checkbutton(box, text="These frames show the dark side, crescent blown out",
                                variable=earth, command=lambda: forget())
    earth_box.pack(anchor="w")
    row = ttk.Frame(box)
    row.pack(fill="x", pady=(6, 0))

    def pick_crescent():
        if crescent_file.get():
            crescent_file.set("")
        else:
            crescent_file.set(filedialog.askopenfilename(
                parent=root, title="Finished stack of the crescent",
                initialdir=str(Path(folders.get(0)).parent) if folders.size() else "",
                filetypes=[("FITS", "*.fit *.fits *.fts")]) or "")
        refresh()

    crescent_btn = ttk.Button(row, text="Blend with crescent stack", command=pick_crescent)
    crescent_btn.pack(side="left")
    crescent_label = ttk.Label(row, text="", style="Muted.TLabel", width=34)
    crescent_label.pack(side="left", padx=8)
    row = ttk.Frame(box)
    row.pack(fill="x", pady=(6, 0))
    ttk.Label(row, text="Earthshine brightness").pack(side="left")
    glow_label = ttk.Label(row, text=f"{GLOW}%", width=5, anchor="e")
    glow = tk.Scale(row, from_=8, to=45, orient="horizontal", showvalue=False,
                    background=ACCENT, troughcolor=BG_INPUT, highlightthickness=0,
                    borderwidth=0, sliderlength=16, width=12, activebackground=ACCENT_ACTIVE)
    glow.set(GLOW)
    glow.configure(command=lambda v: glow_label.configure(text=f"{int(float(v))}%"))
    glow.pack(side="left", fill="x", expand=True, padx=8)
    glow_label.pack(side="left")

    logbox = tk.Text(right, height=4, background=BG_CARD, foreground=TEXT, borderwidth=0,
                     highlightthickness=0, font=(FONT, 9), wrap="word", padx=8, pady=6,
                     state="disabled")
    # Given their space first, so a small window shortens the chart and the list
    logbox.pack(side="bottom", fill="x", before=chart_box)
    earth_part.pack(side="bottom", fill="x", pady=(0, 10), before=chart_box)

    # -- footer
    status = ttk.Label(foot, text="Ready", style="Sub.TLabel")
    status.pack(anchor="w")
    prog = ttk.Progressbar(foot, maximum=1.0)
    prog.pack(fill="x", pady=(4, 10))
    close_btn = ttk.Button(foot, text="Close")
    close_btn.pack(side="left")
    stack_btn = ttk.Button(foot, text="Stack", style="Accent.TButton")
    stack_btn.pack(side="right")
    analyse_btn = ttk.Button(foot, text="Analyse", style="Accent.TButton")
    analyse_btn.pack(side="right", padx=8)
    pair_btn = ttk.Button(foot, text="Line up two pictures ...")
    pair_btn.pack(side="left", padx=8)
    cancel_btn = ttk.Button(foot, text="Cancel", command=state["cancel"].set)
    cancel_btn.pack(side="right")

    def log(text):
        logbox.configure(state="normal")
        logbox.insert("end", text + "\n")
        logbox.see("end")
        logbox.configure(state="disabled")
        siril.log(f"[Moon] {text}")

    def forget():
        """The folder list changed, so the old analysis no longer applies."""
        if state["engine"]:
            state["engine"].close()
            state["engine"] = None
        state["manual"].clear()
        table.delete(*table.get_children())
        refresh()

    def refresh():
        eng = state["engine"]
        if eng is None:
            state["chosen"] = []
            chart.delete("all")
            count_label.configure(text="Analyse first to see the frames.")
            advice.grid_remove()
        else:
            usable = eng.usable()
            if mode.get() == "all":
                chosen = usable
            elif mode.get() == "best":
                chosen = eng.best(percent.get())
            else:
                chosen = [f for f in usable if f.index in state["manual"]]
            state["chosen"] = chosen
            ids = {f.index for f in chosen}
            if mode.get() != "manual":
                state["manual"] = set(ids)
            for f in eng.frames:
                on = f.index in ids
                table.item(str(f.index), values=(
                    "✓" if on else "", f.path.name, "" if f.problem else f"{f.angle:.2f}°",
                    "" if f.problem else f"{f.score:.0f}",
                    "" if f.problem else f"{f.quality:.1f}%", f.problem),
                    tags=("bad",) if f.problem else () if on else ("off",))
            left_out = len(eng.frames) - len(usable)
            count_label.configure(text=f"{len(chosen)} of {len(usable)} usable frames selected."
                                  + (f" {left_out} can't be used, see the list." if left_out else ""))
            text = eng.verdict()
            if chosen:
                text += "\n" + eng.outcome(chosen, opts["weight"].get(),
                                           pick.get() if pick_on.get() else None)
            advice.configure(text=text)
            advice.grid()
            draw(usable, ids)
        busy = state["busy"]
        analyse_btn.state(["disabled" if busy or not folders.size() else "!disabled"])
        stack_btn.state(["disabled" if busy or len(state["chosen"]) < 2 else "!disabled"])
        cancel_btn.state(["!disabled" if busy else "disabled"])
        pair_btn.state(["disabled" if busy else "!disabled"])
        if state["pair_refresh"]:
            state["pair_refresh"]()
        crescent_btn.configure(text="Remove crescent" if crescent_file.get()
                               else "Blend with crescent stack")
        crescent_label.configure(text=Path(crescent_file.get()).name[-36:])
        crescent_btn.state(["!disabled" if earth.get() and not busy else "disabled"])
        earth_box.state(["disabled" if busy else "!disabled"])
        for b in (add_btn, rem_btn, *master_controls):
            b.state(["disabled" if busy else "!disabled"])

    def draw(usable, ids):
        chart.delete("all")
        view_w, view_h = max(chart.winfo_width(), 300), max(chart.winfo_height(), 60)
        if len(usable) < 2:
            chart.configure(scrollregion=(0, 0, view_w, view_h))
            chart_across.grid_remove()
            return
        # Never squeeze the plots: past these limits the chart scrolls instead
        lo_i, hi_i = usable[0].index, usable[-1].index
        axis = 58
        w = max(view_w, axis + 20 + 9 * (hi_i - lo_i))
        h = max(view_h, 260)
        chart.configure(scrollregion=(0, 0, w, h))
        if w > view_w:
            chart_across.grid(row=1, column=0, sticky="ew")
        else:
            chart_across.grid_remove()
        x0, x1 = axis + 6, w - 14

        def x(f):
            return x0 + (x1 - x0) * (f.index - lo_i) / max(hi_i - lo_i, 1)
        plots = []
        for top, title, get, unit in ((0, "Score", lambda f: f.score, ""),
                                      (h / 2, "Rotation", lambda f: f.angle, "°")):
            y0, y1 = top + 30, top + h / 2 - 14
            vals = [get(f) for f in usable]
            lo, hi = min(vals), max(vals)
            if not unit:
                lo, hi = 0, 100
            hi = max(hi, lo + 0.1)
            for v, y in ((hi, y0), (lo, y1)):
                chart.create_line(axis, y, w, y, fill=BORDER)
                plots.append((y, f"{round(v, 1) + 0.0:.1f}{unit}" if unit else f"{v:.0f}"))
            plots.append((top + 12, title))
            for f, v in zip(usable, vals):
                cy = y1 - (y1 - y0) * (v - lo) / (hi - lo)
                on = f.index in ids
                chart.create_oval(x(f) - 2, cy - 2, x(f) + 2, cy + 2, width=0,
                                  fill=ACCENT if on else "#565a6e")
        chart.create_rectangle(0, 0, axis - 2, h, fill=BG_INPUT, width=0,
                               tags=("axis", "axis_back"))
        for y, text in plots:
            title = text in ("Rotation", "Score")
            chart.create_text(6 if title else axis - 8, y, text=text, fill=MUTED,
                              anchor="w" if title else "e", font=(FONT, 8), tags="axis")
        pin_axis()

    def on_table_click(event):
        item = table.identify_row(event.y)
        if not item or state["busy"] or state["engine"] is None:
            return
        idx = int(item)
        if state["engine"].frames[idx].problem:
            return
        mode.set("manual")
        state["manual"] ^= {idx}
        refresh()

    table.bind("<ButtonRelease-1>", on_table_click)
    chart.bind("<Configure>", lambda e: refresh())

    def start(job):
        """Runs job on a worker thread. Only the window's own thread touches
        Tk or Siril: the worker sends everything through the queue."""
        state["busy"] = True
        state["cancel"].clear()
        refresh()

        def run():
            try:
                events.put(("done", job()))
            except Cancelled:
                events.put(("cancelled", None))
            except StackError as e:
                events.put(("problem", str(e)))
            except Exception as e:
                events.put(("error", (e, traceback.format_exc())))
        state["thread"] = threading.Thread(target=run, daemon=True)
        state["thread"].start()

    def do_analyse():
        forget()
        paths = list(folders.get(0, "end"))
        kind = EarthshineStacker if earth.get() else MoonStacker
        extra = {k: path.get() for k, (on, path) in masters.items() if on.get()}

        def job():
            eng = kind(paths, **extra, log=lambda t: events.put(("log", t)),
                       progress=lambda m, f: events.put(("progress", (m, f))),
                       cancel=state["cancel"])
            try:
                eng.analyse()
            except BaseException:
                eng.close()
                raise
            return ("analysed", eng)
        start(job)

    def do_stack():
        eng, frames = state["engine"], list(state["chosen"])
        options = {k: v.get() for k, v in opts.items()}
        options["patches"] = pick.get() if pick_on.get() else None
        crescent_path, level = crescent_file.get() if earth.get() else "", glow.get()

        def job():
            t = time.time()
            # Read it first: a bad file should not cost a whole stacking run
            crescent = read_crescent(crescent_path) if crescent_path else None
            image = eng.stack(frames, **options)
            on = describe(options, eng)
            out = eng.folders[0].parent / "Moon stacks"
            path = eng.save(image, frames, out, f"{len(frames)} frames, options: {on}",
                            options["neutral"])
            if crescent:
                events.put(("log", f"Saved {path}"))
                path = eng.save_blend(crescent, level, out)
            events.put(("log", f"Stacked {len(frames)} frames in {time.time() - t:.0f} s"))
            return ("stacked", path)
        start(job)

    pair_files = [tk.StringVar(value=""), tk.StringVar(value="")]
    pair_note = tk.StringVar(value="")

    def open_pair():
        """A small window of its own, because it has nothing to do with stacking."""
        if state["pair_refresh"]:
            return
        win = tk.Toplevel(root, background=BG_MAIN)
        win.title("Line up two pictures")
        win.transient(root)
        win.resizable(False, False)
        win.geometry(f"+{root.winfo_rootx() + 60}+{root.winfo_rooty() + 60}")
        outer = ttk.Frame(win, style="Main.TFrame", padding=18)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Saves two Moon pictures as matching layers for your photo editor. "
                  "Only position, turn and size of picture 2 change.",
                  style="Sub.TLabel", wraplength=560).pack(anchor="w", pady=(0, 10))
        card = ttk.Labelframe(outer, text="PICTURES", padding=10)
        card.pack(fill="x")
        buttons = []
        for k, (var, text) in enumerate(zip(pair_files, ("Picture 1 (stays as it is)",
                                                         "Picture 2 (moved to fit)"))):
            def choose(var=var, text=text):
                near = next((v.get() for v in (var, *pair_files) if v.get()), "")
                first = str(Path(near).parent) if near else (siril.get_siril_wd() or "")
                kinds = " ".join(f"*{e}" for e in sorted(FITS_EXT | TIFF_EXT | PICTURE_EXT | RAW_EXT))
                found = filedialog.askopenfilename(
                    parent=win, title=text, initialdir=first,
                    filetypes=[("Pictures", kinds), ("All files", "*.*")])
                if found:
                    var.set(found)
                    pair_note.set("")
                    refresh()
            ttk.Label(card, text=text, width=25).grid(row=k, column=0, sticky="w", pady=3)
            btn = ttk.Button(card, text="Choose", command=choose, padding=(10, 3))
            btn.grid(row=k, column=1, padx=8)
            name = ttk.Label(card, style="Muted.TLabel", width=38)
            name.grid(row=k, column=2, sticky="w")
            buttons.append((btn, var, name))
        ttk.Label(outer, textvariable=pair_note, style="Sub.TLabel",
                  wraplength=560).pack(anchor="w", pady=10)
        row = ttk.Frame(outer, style="Main.TFrame")
        row.pack(fill="x")

        def dismiss():
            state["pair_refresh"] = None
            win.destroy()
        ttk.Button(row, text="Close", command=dismiss).pack(side="left")
        go = ttk.Button(row, text="Line up and save", style="Accent.TButton", command=do_pair)
        go.pack(side="right")
        win.protocol("WM_DELETE_WINDOW", dismiss)

        def update():
            for btn, var, name in buttons:
                btn.state(["disabled" if state["busy"] else "!disabled"])
                name.configure(text=Path(var.get()).name[-40:])
            ready = all(v.get() for v in pair_files) and not state["busy"]
            go.state(["!disabled" if ready else "disabled"])
        state["pair_refresh"] = update
        update()

    def do_pair():
        paths = [v.get() for v in pair_files]
        pair_note.set("Working ...")

        def job():
            notes = []

            def tell(text):
                notes.append(text)
                events.put(("log", text))
            saved = PairAligner(*paths, log=tell, cancel=state["cancel"],
                                progress=lambda m, f: events.put(("progress", (m, f)))).run()
            return ("lined up", (saved, notes))
        start(job)

    pair_btn.configure(command=open_pair)
    analyse_btn.configure(command=do_analyse)
    stack_btn.configure(command=do_stack)

    def close():
        if state["busy"]:
            state["closing"] = True
            state["cancel"].set()
            status.configure(text="Stopping ...")
            return
        root.destroy()

    close_btn.configure(command=close)
    root.protocol("WM_DELETE_WINDOW", close)

    def finish(kind, data):
        state["busy"] = False
        prog["value"] = 0
        status.configure(text="Ready")
        if kind != "done":
            pair_note.set("")
        if kind == "done" and data[0] == "analysed":
            state["engine"] = data[1]
            for f in data[1].frames:
                table.insert("", "end", iid=str(f.index))
            status.configure(text="Analysis finished. Choose the frames, then press Stack.")
        elif kind == "done" and data[0] == "lined up":
            saved, notes = data[1]
            for path in saved:
                log(f"Saved {path}")
            pair_note.set("\n".join([*notes, f"Saved in {saved[0].parent}:",
                                     *(p.name for p in saved)]))
            status.configure(text="Finished. Open both files as layers in your photo editor.")
        elif kind == "done":
            log(f"Saved {data[1]}")
            status.configure(text="Finished. The result is open in Siril.")
            try:
                show_in_siril(siril, data[1])
            except Exception as e:
                log(f"Saved, but Siril could not open it: {e}")
        elif kind == "cancelled":
            log("Cancelled")
        elif kind == "problem":
            log(data)
            if not state["closing"]:
                messagebox.showwarning("Moon Alt-Az Stacker", data, parent=root)
        elif kind == "error":
            log(f"Unexpected error: {data[0]}\n{data[1]}")
            if not state["closing"]:
                messagebox.showerror("Moon Alt-Az Stacker", f"Unexpected error: {data[0]}\n\n"
                                     "The details are in Siril's log.", parent=root)
        refresh()

    def poll():
        latest = None
        try:
            while True:
                kind, data = events.get_nowait()
                if kind == "progress":
                    latest = data
                elif kind == "log":
                    log(data)
                else:
                    latest = None
                    finish(kind, data)
                    if state["closing"]:
                        root.destroy()
                        return
        except queue.Empty:
            pass
        if latest and state["busy"]:
            status.configure(text=latest[0])
            prog["value"] = latest[1]
        root.after(80, poll)

    # Start with Siril's current folder, or its "lights" subfolder
    try:
        wd = Path(siril.get_siril_wd())
        for candidate in (wd, wd / "lights"):
            if candidate.is_dir() and len(list_images([candidate])) >= 2:
                folders.insert("end", str(candidate))
                break
    except Exception:
        pass
    refresh()
    poll()
    try:
        root.mainloop()
    finally:
        if state["engine"]:
            state["engine"].close()


# --------------------------------------------------------------------------
# Start
# --------------------------------------------------------------------------

def run_command_line(siril, args):
    folders = [a for a in args if not a.startswith("-")]
    flags = dict((a[1:].split("=", 1) + [""])[:2] for a in args if a.startswith("-"))
    known = {"best", "out", "nolocal", "noweight", "noreject", "nocolour", "noneutral", "crop",
             "earthshine", "crescent", "glow", "darks", "flats", "patches", "lineup"}
    if set(flags) - known:
        raise StackError(f"Unknown option: {', '.join(sorted(set(flags) - known))}")
    if "lineup" in flags:
        if len(folders) != 2:
            raise StackError("-lineup needs exactly two pictures.")
        for path in PairAligner(*folders, log=lambda t: siril.log(f"[Moon] {t}")).run(
                flags.get("out") or None):
            siril.log(f"[Moon] Saved {path}")
        return
    out = flags.get("out") or str(Path(folders[0]).parent / "Moon stacks")
    crescent = read_crescent(flags["crescent"]) if flags.get("crescent") else None
    kind = EarthshineStacker if "earthshine" in flags or crescent else MoonStacker
    eng = kind(folders, log=lambda t: siril.log(f"[Moon] {t}"), work_dir=out,
               darks=flags.get("darks") or None, flats=flags.get("flats") or None)
    try:
        eng.analyse()
        frames = eng.best(float(flags["best"])) if flags.get("best") else eng.usable()
        options = {k: f"no{k}" not in flags for k in ("local", "weight", "reject", "colour", "neutral")}
        options["crop"] = "crop" in flags
        options["patches"] = float(flags["patches"]) if flags.get("patches") else None
        image = eng.stack(frames, **options)
        on = describe(options, eng)
        path = eng.save(image, frames, out, f"{len(frames)} frames, options: {on}",
                        options["neutral"])
        siril.log(f"[Moon] Saved {path}")
        if crescent:
            path = eng.save_blend(crescent, float(flags.get("glow") or GLOW), out)
            siril.log(f"[Moon] Saved {path}")
        show_in_siril(siril, path)
    finally:
        eng.close()


def main():
    siril = s.SirilInterface()
    try:
        siril.connect()
    except Exception as e:
        print(f"Could not connect to Siril. Run this from Siril's Scripts menu. ({e})")
        return
    try:
        try:
            siril.cmd("requires", MIN_SIRIL_VERSION)
        except Exception:
            siril.log(f"This script needs Siril {MIN_SIRIL_VERSION} or newer.")
            return
        args = [a for a in sys.argv[1:] if a]
        if any(not a.startswith("-") for a in args):
            run_command_line(siril, args)
        else:
            try:
                import tkinter
            except ImportError as e:
                raise StackError(f"Siril's Python has no tkinter, so the window can't open ({e}). "
                                 "Give at least one image folder after the script name instead.")
            try:
                run_window(siril)
            except tkinter.TclError as e:
                siril.log(f"[Moon] Could not open the window ({e}). Without one, give at "
                          "least one image folder after the script name.")
    except StackError as e:
        siril.log(f"[Moon] {e}")
    finally:
        siril.disconnect()


if __name__ == "__main__":
    main()
