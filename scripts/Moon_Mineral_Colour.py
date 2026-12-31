"""
Moon_Mineral_Colour.py                                           Version 0.5

A Siril Python script (Siril 1.4+) that brings out the mineral colours of the
Moon in the colour image that is open in Siril.

WHY PLAIN SATURATION FAILS
  The Moon's real colour differences are tiny, around 1%. A refractor focuses
  blue less sharply than green, which leaves fringes several times stronger
  than that along every crater rim and the limb. Saturation boosts whatever
  colour is strongest, so it paints the edges and leaves the surface grey.
  Sharpening the image first makes the fringes stronger still.

WHAT IT DOES
  1. Measures how much softer red and blue are than green, and takes that
     difference out of the colour, so fringes no longer count as colour.
  2. Smooths the colour only. All the sharp detail stays in the brightness.
  3. Boosts the remaining colour around a neutral average Moon. No colour is
     invented: with strength 0 the Moon is grey. The brightness of every pixel
     stays what it was.

WHEN TO USE IT
  After stacking and sharpening, before stretching or any saturation.

THE PREVIEW
  Shows the picture exactly as Apply will make it, in its real brightness. If
  Siril shows it brighter, Siril's display is stretched (AutoStretch, or the
  sliders under the picture). That changes only the view, not the picture.

LOOKING AROUND
  Scroll over the picture to zoom, drag to move, or use the +, - and Fit buttons.

COMMAND LINE (optional, no window):
  pyscript Moon_Mineral_Colour.py -strength=12 [-smooth=6]
"""

import math
import sys

import sirilpy as s

s.ensure_installed("numpy", "Pillow")
try:
    import cv2
except ImportError:
    s.ensure_installed("opencv-python-headless")
    import cv2
import numpy as np

VERSION = "0.5"
STRENGTH, SMOOTH = 12, 6
LUM = np.array([0.3, 0.6, 0.1], np.float32)     # mostly green: the sharpest channel


class MoonError(Exception):
    """A problem the user can act on. Shown as a plain message."""


def blur(img, sigma):
    """Gaussian blur. A wide one leaves nothing fine behind, so it is done on a
    smaller copy, which is many times faster."""
    k = int(sigma / 4)
    if k < 2:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    h, w = img.shape
    small = cv2.resize(img, (-(-w // k), -(-h // k)), interpolation=cv2.INTER_AREA)
    # Shrinking already blurs by about k / sqrt(12) pixels
    small = cv2.GaussianBlur(small, (0, 0), math.sqrt((sigma / k) ** 2 - 1 / 12))
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def fit_circle(pts):
    A = np.c_[pts, np.ones(len(pts))]
    a, b, c = np.linalg.lstsq(A, (pts ** 2).sum(1), rcond=None)[0]
    return a / 2, b / 2, math.sqrt(max(c + (a * a + b * b) / 4, 0))


def find_moon(green):
    """Centre and radius from the bright limb. RANSAC ignores the terminator."""
    small = blur(cv2.resize(green, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 1.5)
    lo, hi = np.percentile(small[::4, ::4], [1, 99.8])
    if hi - lo < 1e-5:
        raise MoonError("The image looks blank.")
    u8 = (np.clip((small - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    otsu, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_OTSU)
    contours, _ = cv2.findContours((u8 > otsu * 0.6).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    problem = MoonError("No whole Moon was found. The limb has to be visible in the image.")
    if not contours:
        raise problem
    pts = max(contours, key=cv2.contourArea)[:, 0].astype(np.float64)
    h, w = small.shape
    pts = pts[(pts[:, 0] > 2) & (pts[:, 1] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] < h - 3)]
    if len(pts) < 60:
        raise problem
    rng = np.random.default_rng(1)
    best, best_n = None, 0
    for _ in range(300):
        x, y, r = fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if 20 < r < 3 * max(h, w):
            ok = np.abs(np.hypot(pts[:, 0] - x, pts[:, 1] - y) - r) < 1.5
            if ok.sum() > best_n:
                best, best_n = ok, int(ok.sum())
    if best is None or best_n < 0.25 * len(pts):
        raise problem
    x, y, r = fit_circle(pts[best])
    return x * 2 + 0.5, y * 2 + 0.5, r * 2


class MineralMoon:
    def __init__(self, data):
        if data is None or data.ndim != 3 or data.shape[0] != 3:
            raise MoonError("Open a colour (RGB) Moon image in Siril first.")
        img = data.astype(np.float32)
        if data.dtype.kind in "iu":
            img /= np.float32(np.iinfo(data.dtype).max)
        cx, cy, self.radius = find_moon(img[1])
        h, w = img.shape[1:]
        yy, xx = np.ogrid[:h:3, :w:3]
        sky = np.hypot(xx - cx, yy - cy) > 1.1 * self.radius
        self.sky = (np.median(img[:, ::3, ::3][:, sky], axis=1) if sky.sum() > 60
                    else np.zeros(3)).astype(np.float32)
        # The brightness that has to stay as it is, everywhere in the image
        self.lum = np.tensordot(LUM, img, 1)
        self.dark = float(LUM @ self.sky)
        whole = np.maximum(img - self.sky[:, None, None], 0)
        # Colour is only worked out in a box around the Moon. The sky outside it
        # has no colour to bring out.
        reach = self.radius * 1.2
        self.box = (slice(max(0, int(cy - reach)), min(h, int(cy + reach) + 1)),
                    slice(max(0, int(cx - reach)), min(w, int(cx + reach) + 1)))
        img = whole[(slice(None), *self.box)].copy()
        yy, xx = np.mgrid[self.box].astype(np.float32)
        self.r = np.hypot(xx - np.float32(cx), yy - np.float32(cy)) / np.float32(self.radius)
        self.scale = self.radius / 700.0
        face = self.r < 0.9
        # Skip the night side: it is nearly black, so its colour is only noise
        glow = blur(img[1], 3 * self.scale)
        lit = glow > 0.15 * np.percentile(glow[self.r < 0.97], 99.5)
        if (face & lit).sum() < 0.05 * face.sum():
            raise MoonError("This crescent is too thin to measure its mineral colour.")
        # Neutral average Moon. Works whether or not the image was balanced.
        level = np.array([c[face & lit].mean() for c in img], np.float32)
        balance = level[1] / np.maximum(level, 1e-6)
        img *= balance[:, None, None]
        self.img = img
        # The outermost rim is left out: its colour is lens blur, not rock
        self.mask = ((self.r < 0.97) & lit).astype(np.float32)
        self.face = (self.r < 0.93) & lit
        self.green = self._soften_green()
        self.fade = np.clip((1.0 - self.r) / 0.02, 0, 1)

    def _soften_green(self):
        """Green, blurred the way the lens blurred red and blue. Dividing by it
        instead of plain green cancels the fringes and leaves true colour."""
        g = self.img[1]
        high = lambda i: i - blur(i, 30 * self.scale)
        steps = [blur(g, q * self.scale) - g for q in (1.5, 3, 6, 12, 24)]
        pick = np.flatnonzero(self.face)[::7]
        even = 1 / np.maximum(blur(g, 10 * self.scale), 0.02 * g.max()).ravel()[pick]
        A = np.stack([high(q).ravel()[pick] * even for q in steps], 1)
        out = [g, g, g]
        for c in (0, 2):
            b = high(self.img[c] - g).ravel()[pick] * even
            k = np.linalg.lstsq(A, b, rcond=None)[0]
            out[c] = g + sum(np.float32(a) * q for a, q in zip(k, steps))
        return out

    def colour(self, smooth):
        """Smoothed log colour of red and blue against green. Pixels outside
        the mask borrow from the nearest surface. Covers the whole image."""
        near = max(smooth * self.scale, 0.5)
        weight = blur(self.mask, near) + 1e-3 * blur(self.mask, near * 4)

        def soft(i):
            i = i * self.mask
            return np.maximum((blur(i, near) + 1e-3 * blur(i, near * 4))
                              / np.maximum(weight, 1e-7), 1e-5)
        out = []
        for c in (0, 2):
            q = np.log(soft(self.img[c]) / soft(self.green[c]))
            whole = np.zeros_like(self.lum)
            whole[self.box] = (q - np.median(q[self.face])) * self.fade
            out.append(whole)
        return out

    @staticmethod
    def render(lum, dark, colour, strength):
        """The finished picture: colour added, brightness unchanged. dark is the
        brightness of the sky, which has no colour of its own."""
        red, blue = (np.exp(np.clip(strength * c, -1.5, 1.5)) for c in colour)
        rgb = np.stack([red, np.ones_like(red), blue])
        light = np.maximum(lum - dark, 0)
        rgb = rgb * (light / np.tensordot(LUM, rgb, 1)) + (lum - light)
        # Where a colour would pass white, soften that colour instead of making
        # the pixel, or the whole Moon, darker
        top = rgb.max(axis=0)
        room = np.where(top > 1, np.clip(1 - lum, 0, None) / np.maximum(top - lum, 1e-6), 1)
        return np.clip(lum + (rgb - lum) * np.minimum(room, 1), 0, 1).astype(np.float32)

    def result(self, strength, smooth):
        return self.render(self.lum, self.dark, self.colour(smooth), strength)


def siril_display(siril):
    """How Siril's own view differs from the real brightness, or nothing."""
    try:
        from sirilpy.enums import STFType
        kind = STFType(siril.get_siril_stf())
        if kind != STFType.LINEAR_DISPLAY:
            return {STFType.AUTOSTRETCH_DISPLAY: "AutoStretch",
                    STFType.HISTEQ_DISPLAY: "Histogram"}.get(
                        kind, kind.name.split("_")[0].capitalize()) + " display mode"
        low, high, _ = siril.get_siril_slider_state(float_range=True)
        return "brightness sliders" if low > 0.01 or high < 0.98 else ""
    except Exception:
        return ""       # only used for a hint


def put_in_siril(siril, image, like):
    if like.dtype.kind in "iu":
        image = np.rint(image * np.iinfo(like.dtype).max).astype(like.dtype)
    with siril.image_lock():
        siril.undo_save_state("Mineral Moon colour")
        siril.set_image_pixeldata(np.ascontiguousarray(image))


BG, CARD, INPUT = "#14151c", "#1b1d27", "#22242f"
TEXT, MUTED, ACCENT, ACCENT_TEXT = "#e8e9ee", "#9a9db2", "#2dd4c4", "#0b1220"
FONT = "Segoe UI"


def run_window(siril):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"Moon Mineral Colour {VERSION}")
    root.configure(background=BG)
    root.withdraw()
    state = {"fit": True, "zoom": 1.0, "middle": (0.0, 0.0)}
    size = max(360, min(680, root.winfo_screenheight() - 380))

    # The picture is packed last, so the controls keep their room when the
    # window gets small and the picture takes all the rest.
    tools = tk.Frame(root, background=BG)
    tools.pack(side="top", fill="x", padx=16, pady=(12, 6))
    controls = tk.Frame(root, background=BG)
    controls.pack(side="bottom", fill="x")
    view = tk.Canvas(root, width=size, height=size, background="black", highlightthickness=0,
                     cursor="fleur")
    view.pack(side="top", fill="both", expand=True, padx=16, pady=(0, 8))

    def slider(text, start, lo, hi):
        row = tk.Frame(controls, background=BG)
        row.pack(fill="x", padx=16, pady=2)
        tk.Label(row, text=text, width=18, anchor="w", background=BG, foreground=TEXT,
                 font=(FONT, 10)).pack(side="left")
        value = tk.Label(row, text=str(start), width=4, background=BG, foreground=TEXT,
                         font=(FONT, 10))
        value.pack(side="right")
        scale = tk.Scale(row, from_=lo, to=hi, orient="horizontal", showvalue=False,
                         background=ACCENT, troughcolor=INPUT, highlightthickness=0,
                         borderwidth=0, sliderlength=18, width=13, activebackground=ACCENT)
        scale.set(start)
        scale.pack(side="left", fill="x", expand=True)
        return scale, value

    strength, strength_text = slider("Colour strength", STRENGTH, 0, 30)
    smooth, smooth_text = slider("Colour smoothness", SMOOTH, 2, 20)
    note = tk.Label(controls, text="", background=BG, foreground=MUTED, font=(FONT, 9),
                    anchor="w", justify="left", wraplength=size)
    note.pack(fill="x", padx=16, pady=(6, 0))
    note.bind("<Configure>", lambda e: note.configure(wraplength=max(e.width - 8, 200)))
    row = tk.Frame(controls, background=BG)
    row.pack(fill="x", padx=16, pady=(10, 16))

    def button(text, command, main=False, parent=row):
        return tk.Button(parent, text=text, command=command, relief="flat", borderwidth=0,
                         highlightthickness=0,
                         padx=14, pady=7, font=(FONT, 10, "bold" if main else "normal"),
                         background=ACCENT if main else INPUT,
                         foreground=ACCENT_TEXT if main else TEXT,
                         disabledforeground=MUTED,
                         activebackground="#25b8ab" if main else "#2a2d3d",
                         activeforeground=ACCENT_TEXT if main else TEXT)

    # -- the picture. "zoom" is screen pixels per image pixel, "middle" the image
    #    point at the centre of the view, counted from the top left as displayed.

    def view_size():
        w, h = view.winfo_width(), view.winfo_height()
        return (w, h) if w > 1 and h > 1 else (size, size)

    def fit_zoom():
        (vw, vh), (h, w) = view_size(), state["lum"].shape
        return min(vw / w, vh / h)

    def place():
        """Applies Fit, and keeps the picture from being dragged out of sight."""
        h, w = state["lum"].shape
        if state["fit"]:
            state["zoom"], state["middle"] = fit_zoom(), (w / 2, h / 2)
        middle = []
        for at, length, seen in zip(state["middle"], (w, h), view_size()):
            half = seen / state["zoom"] / 2
            middle.append(length / 2 if half * 2 >= length else min(max(at, half), length - half))
        state["middle"] = tuple(middle)

    def zoom_by(factor, at=None):
        """Zooms, keeping the image point under the mouse where it is."""
        if "lum" not in state:
            return
        place()
        vw, vh = view_size()
        dx, dy = (at[0] - vw / 2, at[1] - vh / 2) if at else (0, 0)
        old, fit = state["zoom"], fit_zoom()
        new = min(max(old * factor, min(fit, 1.0)), max(8.0, fit))
        x, y = state["middle"]
        state["middle"] = (x + dx / old - dx / new, y + dy / old - dy / new)
        state["zoom"], state["fit"] = new, new <= fit
        moved()

    def show_fit():
        state["fit"] = True
        moved()

    def on_wheel(event):
        zoom_by(1.25 if event.num == 4 or event.delta > 0 else 0.8, (event.x, event.y))

    def on_grab(event):
        state["grab"] = (event.x, event.y)

    def on_drag(event):
        if "lum" not in state or "grab" not in state:
            return
        (gx, gy), (x, y) = state["grab"], state["middle"]
        state["grab"] = (event.x, event.y)
        state["middle"] = (x - (event.x - gx) / state["zoom"], y - (event.y - gy) / state["zoom"])
        moved()

    def moved(*_):
        """The visible part changed: cut it out again, once per screen update."""
        state.pop("seen", None)
        if not state.get("waiting"):
            state["waiting"] = root.after_idle(redraw)

    def cut_out():
        """Only the visible part of the full-size image, scaled to the screen."""
        place()
        (vw, vh), (h, w), z = view_size(), state["lum"].shape, state["zoom"]
        x0, y0 = state["middle"][0] - vw / z / 2, state["middle"][1] - vh / z / 2
        a, b = max(0, math.floor(x0)), min(w, math.ceil(x0 + vw / z))
        c, d = max(0, math.floor(y0)), min(h, math.ceil(y0 + vh / z))
        shape = max(1, round((b - a) * z)), max(1, round((d - c) * z))
        how = cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR if z < 3 else cv2.INTER_NEAREST

        def part(plane):
            # Siril keeps the bottom row first
            return cv2.resize(np.ascontiguousarray(plane[::-1][c:d, a:b]), shape,
                              interpolation=how)
        state["seen"] = (part(state["lum"]), [part(q) for q in state["colour"]],
                         (round((a - x0) * z), round((c - y0) * z)))

    def new_colour(*_):
        """Smoothness changed: work the colour out again at full size."""
        state["timer"] = None
        state["colour"] = state["moon"].colour(smooth.get())
        moved()

    def on_smooth(_):
        smooth_text.configure(text=str(smooth.get()))
        if "moon" in state:
            if state.get("timer"):
                root.after_cancel(state["timer"])
            state["timer"] = root.after(200, new_colour)

    def redraw(*_):
        strength_text.configure(text=str(strength.get()))
        state["waiting"] = None
        if "colour" not in state:
            return
        if "seen" not in state:
            cut_out()
        lum, colour, corner = state["seen"]
        rgb = MineralMoon.render(lum, state["dark"], colour, strength.get())
        pix = (np.moveaxis(rgb, 0, -1) * 255 + 0.5).astype(np.uint8)
        state["photo"] = ImageTk.PhotoImage(Image.fromarray(pix), master=root)
        view.delete("all")
        view.create_image(*corner, image=state["photo"], anchor="nw")
        zoom_text.configure(text=f"{state['zoom'] * 100:.0f}%")

    def show_plain(data):
        """Opens the window on the uncoloured image while the colour is worked out."""
        if "moon" in state or data is None or data.ndim != 3 or data.shape[0] != 3:
            return
        full = np.iinfo(data.dtype).max if data.dtype.kind in "iu" else 1
        lum = np.tensordot(LUM / np.float32(full), data.astype(np.float32), 1)
        flat = np.zeros_like(lum)
        state.update(lum=lum, dark=0.0, colour=[flat, flat])
        note.configure(text="Working out the colour...")
        root.update_idletasks()
        root.deiconify()
        moved()
        root.update()

    def read():
        try:
            data = siril.get_image_pixeldata() if siril.is_image_loaded() else None
            show_plain(data)
            moon = MineralMoon(data)
        except MoonError as e:
            messagebox.showwarning("Moon Mineral Colour", str(e), parent=root)
            return False
        if "lum" in state and state["lum"].shape != moon.lum.shape:
            state["fit"] = True
        state.update(moon=moon, original=data, name=siril.get_image_filename(), lum=moon.lum,
                     dark=moon.dark)
        new_colour()
        display = siril_display(siril)
        note.configure(text="The preview shows the real brightness, exactly as Apply will make it. "
                       + (f"Siril may look different, because its {display} changes the view. "
                          if display else "")
                       + "You can undo Apply in Siril. Nothing is saved until you save it.")
        return True

    def apply():
        if siril.get_image_filename() != state["name"]:
            messagebox.showwarning("Moon Mineral Colour", "A different image is open in Siril "
                                   "now. Click Read image again first.", parent=root)
            return
        root.configure(cursor="watch")
        root.update_idletasks()
        try:
            put_in_siril(siril, state["moon"].result(strength.get(), smooth.get()),
                         state["original"])
            siril.log(f"[Moon] Mineral colour applied: strength {strength.get()}, "
                      f"smoothness {smooth.get()}")
            note.configure(text="Applied. Move the sliders and apply again to change it: it "
                                "always starts from the image as it was read.")
        except Exception as e:
            messagebox.showerror("Moon Mineral Colour", f"Siril refused the image: {e}",
                                 parent=root)
        finally:
            root.configure(cursor="")

    button("Close", root.destroy).pack(side="left")
    button("Apply", apply, main=True).pack(side="right")
    button("Read image again", read).pack(side="right", padx=8)
    for text, command in (("+", lambda: zoom_by(1.25)), ("\u2212", lambda: zoom_by(0.8)),
                          ("Fit", show_fit)):
        button(text, command, parent=tools).pack(side="left", padx=(0, 6))
    zoom_text = tk.Label(tools, text="", background=BG, foreground=TEXT, font=(FONT, 10))
    zoom_text.pack(side="left", padx=6)
    tk.Label(tools, text="Scroll to zoom, drag to move", background=BG, foreground=MUTED,
             font=(FONT, 9)).pack(side="right")
    for wheel in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        view.bind(wheel, on_wheel)
    view.bind("<ButtonPress-1>", on_grab)
    view.bind("<B1-Motion>", on_drag)
    view.bind("<Configure>", moved)
    strength.configure(command=redraw)
    smooth.configure(command=on_smooth)
    if not read():
        root.destroy()
        return
    root.update_idletasks()
    root.minsize(460, root.winfo_reqheight() - size + 160)
    root.deiconify()
    root.mainloop()


def main():
    siril = s.SirilInterface()
    try:
        siril.connect()
    except Exception as e:
        print(f"Could not connect to Siril. Run this from Siril's Scripts menu. ({e})")
        return
    try:
        siril.cmd("requires", "1.4.0")
        flags = dict((a[1:].split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("-"))
        if "strength" in flags:
            data = siril.get_image_pixeldata() if siril.is_image_loaded() else None
            out = MineralMoon(data).result(float(flags["strength"]),
                                           float(flags.get("smooth") or SMOOTH))
            put_in_siril(siril, out, data)
            siril.log("[Moon] Mineral colour applied")
        else:
            run_window(siril)
    except MoonError as e:
        siril.log(f"[Moon] {e}")
    finally:
        siril.disconnect()


if __name__ == "__main__":
    main()
