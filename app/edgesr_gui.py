"""EdgeSR desktop app: upscale an image x2 / x4 with a trained EdgeSR checkpoint and compare it with bicubic.

Run:   .venv/Scripts/python app/edgesr_gui.py [image]

Keys:  Ctrl+O open · Ctrl+S save · Enter upscale · F fit · 1/2/4 zoom 100/200/400 % · +/- zoom
       Left/Right move the divider · mouse wheel zooms · drag pans · drag the divider to compare
"""
import csv
import os
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter import font as tkfont

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from edgesr import load_checkpoint, n_params  # noqa: E402
from train import y_psnr  # noqa: E402

RESULTS = ROOT / "results" / "m2"
EXP_NAMES = {"P0": "P0 plain", "P1": "P1 rep→fold", "P2": "P2 rep + Sobel"}
TILE, PAD = 256, 8  # LR tile; PAD > receptive-field radius (6 convs -> 6 px), so tiled output == whole-image output
BIG_OUTPUT_MP = 50  # ask before producing a larger output

BG, PANEL, TEXT, MUTED, ACCENT, ACCENT_DARK = "#18181b", "#f4f4f5", "#18181b", "#a1a1aa", "#2563eb", "#1d4ed8"


# ----------------------------------------------------------------------------- engine (no GUI)

def list_models():
    """[(label, path, scale)] for every trained run in results/m2, best validation PSNR-Y first within a scale."""
    rows, summary = [], RESULTS / "summary.csv"
    if summary.exists():
        with open(summary, newline="") as fh:
            for r in csv.DictReader(fh):
                path = RESULTS / r["run"] / "best_folded.pt"
                if path.exists():
                    extra = f"λ={r['lam']}" if r["exp"] == "P2" else f"seed {r['seed']}"
                    psnr = float(r["best_val_psnr_y"])
                    label = f"{EXP_NAMES.get(r['exp'], r['exp'])} · {extra} · {psnr:.2f} dB"
                    rows.append((label, path, int(r["scale"]), psnr))
    rows.sort(key=lambda r: (r[2], -r[3]))
    return [r[:3] for r in rows]


def to_tensor(img):
    """PIL image -> 1x3xHxW float32 RGB in [0, 1] (the model's I/O contract)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(a.transpose(2, 0, 1).copy())[None]


def to_image(t):
    a = (t[0].clamp(0, 1).permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(a)


def bicubic(x, s):
    return F.interpolate(x, scale_factor=s, mode="bicubic", align_corners=False).clamp(0, 1)


@torch.no_grad()
def upscale(model, x, progress=None, tile=TILE, pad=PAD):
    """Tiled forward pass: same result as model(x), bounded memory, and a progress callback per tile."""
    s, (h, w) = model.scale, x.shape[-2:]
    out = torch.empty(1, 3, h * s, w * s)
    tiles = [(y, z) for y in range(0, h, tile) for z in range(0, w, tile)]
    for k, (y0, x0) in enumerate(tiles):
        y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
        a, b = max(y0 - pad, 0), max(x0 - pad, 0)
        sr = model(x[..., a:min(y1 + pad, h), b:min(x1 + pad, w)])
        out[..., y0 * s:y1 * s, x0 * s:x1 * s] = sr[..., (y0 - a) * s:(y1 - a) * s, (x0 - b) * s:(x1 - b) * s]
        if progress:
            progress((k + 1) / len(tiles))
    return out


def make_lr(hr, s):
    """Demo mode: crop to a multiple of s, then bicubic-downscale by s. Returns (hr, lr)."""
    w, h = hr.size
    hr = hr.crop((0, 0, w - w % s, h - h % s))
    return hr, hr.resize((hr.width // s, hr.height // s), Image.BICUBIC)


def run_job(model, img, demo, threads, progress=None):
    """Everything the Upscale button does, off the GUI thread. Returns a dict of images, timings and PSNR."""
    torch.set_num_threads(threads)
    s, hr = model.scale, None
    if demo:
        hr, img = make_lr(img, s)
    x = to_tensor(img)
    with torch.no_grad():
        model(x[..., :16, :16])  # warm-up so the timing below is not the first call
    t0 = time.perf_counter()
    bic = bicubic(x, s)
    t1 = time.perf_counter()
    sr = upscale(model, x, progress)
    t2 = time.perf_counter()
    res = dict(bicubic=to_image(bic), sr=to_image(sr), lr_size=img.size, scale=s, threads=threads,
               ms_bic=(t1 - t0) * 1e3, ms_sr=(t2 - t1) * 1e3, params=n_params(model))
    if demo:
        ref = to_tensor(hr)
        res.update(psnr_bic=y_psnr(bic, ref, s), psnr_sr=y_psnr(sr, ref, s))
    return res


# ----------------------------------------------------------------------------- split before/after view

class SplitView(tk.Canvas):
    """Shows one image, or two same-size images split by a draggable divider. Wheel zooms, drag pans."""

    GRAB = 12  # px either side of the divider that grab it

    def __init__(self, master, on_view=None):
        super().__init__(master, bg=BG, highlightthickness=0, takefocus=1, cursor="")
        self.left = self.right = None
        self.labels = ("", "")
        self.placeholder = "Open an image to start\n\nCtrl+O  open      Enter  upscale      Ctrl+S  save"
        self.z, self.ox, self.oy, self.split = 1.0, 0.0, 0.0, 0.5
        self.fit_mode, self.on_view = True, on_view
        self._cache = self._photo = self._drag = None
        self.bind("<Configure>", lambda e: self.fit() if self.fit_mode else self.redraw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._move)
        self.bind("<ButtonRelease-1>", lambda e: setattr(self, "_drag", None))
        self.bind("<Motion>", self._hover)
        self.bind("<MouseWheel>", lambda e: self.zoom_to(self.z * (1.25 if e.delta > 0 else 0.8), e.x, e.y))
        self.bind("<Left>", lambda e: self.move_split(-0.05))
        self.bind("<Right>", lambda e: self.move_split(0.05))

    def size(self):
        return max(self.winfo_width(), 1), max(self.winfo_height(), 1)

    def set_images(self, left, right=None, labels=("", "")):
        self.left, self.right, self.labels, self._cache = left, right, labels, None
        self.fit()

    def fit(self):
        if self.left:
            (cw, ch), (w, h) = self.size(), self.left.size
            self.z = min(cw / w, ch / h)
            self.ox, self.oy = (w - cw / self.z) / 2, (h - ch / self.z) / 2
        self.fit_mode = True
        self.redraw()

    def zoom_to(self, z, cx=None, cy=None):
        if not self.left:
            return
        cw, ch = self.size()
        cx, cy = cw / 2 if cx is None else cx, ch / 2 if cy is None else cy
        ix, iy = self.ox + cx / self.z, self.oy + cy / self.z  # image point under the cursor stays put
        self.z = min(max(z, 0.05), 32)
        self.ox, self.oy = ix - cx / self.z, iy - cy / self.z
        self.fit_mode = False
        self.redraw()

    def move_split(self, d):
        if self.right:
            self.split = min(max(self.split + d, 0), 1)
            self.redraw()

    def _views(self):
        """Visible part of each image, resized for the screen. Cached so dragging the divider only re-composites."""
        key = (self.z, self.ox, self.oy, self.size())
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        (cw, ch), (w, h) = self.size(), self.left.size
        x0, y0 = max(self.ox, 0), max(self.oy, 0)
        x1, y1 = min(self.ox + cw / self.z, w), min(self.oy + ch / self.z, h)
        res = None
        if x1 > x0 and y1 > y0:
            dw, dh = max(1, round((x1 - x0) * self.z)), max(1, round((y1 - y0) * self.z))
            mode = Image.NEAREST if self.z >= 1 else Image.BILINEAR  # zoomed in: show the real pixels, no smoothing
            imgs = [im.resize((dw, dh), mode, box=(x0, y0, x1, y1)) for im in (self.left, self.right) if im]
            res = (round((x0 - self.ox) * self.z), round((y0 - self.oy) * self.z), imgs)
        self._cache = (key, res)
        return res

    def redraw(self):
        self.delete("all")
        cw, ch = self.size()
        if not self.left:
            self.create_text(cw / 2, ch / 2, text=self.placeholder, fill=MUTED, justify="center", font="TkHeadingFont")
            return
        view = self._views()
        sx = round(self.split * cw)
        if view:
            px, py, imgs = view
            comp = imgs[0]
            if len(imgs) == 2:
                dx = min(max(sx - px, 0), comp.width)
                comp = comp.copy()
                comp.paste(imgs[1].crop((dx, 0, comp.width, comp.height)), (dx, 0))
            self._photo = ImageTk.PhotoImage(comp)
            self.create_image(px, py, image=self._photo, anchor="nw")
        if self.right:
            self.create_line(sx, 0, sx, ch, fill="white", width=2)
            self.create_oval(sx - 16, ch / 2 - 16, sx + 16, ch / 2 + 16, fill="white", outline="#3f3f46", width=2)
            self.create_text(sx, ch / 2, text="◀ ▶", fill=TEXT, font="TkSmallCaptionFont")
            self._label(12, 12, self.labels[0], "nw")
            self._label(cw - 12, 12, self.labels[1], "ne")
        elif self.labels[0]:
            self._label(12, 12, self.labels[0], "nw")
        if self.on_view:
            self.on_view(self.z)

    def _label(self, x, y, text, anchor):
        t = self.create_text(x + (8 if anchor == "nw" else -8), y + 5, text=text, anchor=anchor, fill="white",
                             font="TkHeadingFont")
        x0, y0, x1, y1 = self.bbox(t)
        self.tag_lower(self.create_rectangle(x0 - 8, y0 - 5, x1 + 8, y1 + 5, fill="#000000", outline=""), t)

    def _near_split(self, x):
        return self.right is not None and abs(x - self.split * self.size()[0]) <= self.GRAB

    def _press(self, e):
        self.focus_set()
        if self._near_split(e.x):
            self._drag = ("split",)
        elif self.left:
            self._drag = ("pan", e.x, e.y, self.ox, self.oy)

    def _move(self, e):
        if not self._drag:
            return
        if self._drag[0] == "split":
            self.split = min(max(e.x / self.size()[0], 0), 1)
        else:
            _, x, y, ox, oy = self._drag
            self.ox, self.oy, self.fit_mode = ox - (e.x - x) / self.z, oy - (e.y - y) / self.z, False
        self.redraw()

    def _hover(self, e):
        self.configure(cursor="sb_h_double_arrow" if self._near_split(e.x) else ("fleur" if self.left else ""))


# ----------------------------------------------------------------------------- main window

class App(ttk.Frame):
    def __init__(self, root, image_path=None):
        super().__init__(root, padding=0)
        self.root = root
        self.models = list_models()
        self.cache = {}  # checkpoint path -> loaded model
        self.q = queue.Queue()
        self.image = self.image_path = self.result = None
        self.busy = False

        self.scale = tk.IntVar(value=2)
        self.model_var = tk.StringVar()
        self.demo = tk.BooleanVar(value=False)
        self.threads = tk.IntVar(value=torch.get_num_threads())

        self._style()
        self._build()
        self._refresh_models()
        self.pack(fill="both", expand=True)
        self.after(50, self._poll)
        if image_path:
            self.after(100, lambda: self.open_image(image_path))

    # --- layout
    def _style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
            tkfont.nametofont(name).configure(size=10)
        tkfont.nametofont("TkHeadingFont").configure(size=10, weight="bold")
        st.configure(".", background=PANEL, foreground=TEXT)
        st.configure("TButton", padding=(12, 6))
        st.configure("Accent.TButton", background=ACCENT, foreground="white", bordercolor=ACCENT_DARK)
        st.map("Accent.TButton", background=[("disabled", "#93c5fd"), ("active", ACCENT_DARK)],
               foreground=[("disabled", "#eff6ff")])
        st.configure("Metric.TLabel", font="TkHeadingFont")
        st.configure("Hint.TLabel", foreground="#52525b")

    def _build(self):
        bar = ttk.Frame(self, padding=(12, 10, 12, 4))
        bar.pack(fill="x")
        self.b_open = ttk.Button(bar, text="Open image…", command=self.ask_open)
        self.b_open.pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(bar, text="Scale").pack(side="left", padx=(0, 6))
        self.r_scale = [ttk.Radiobutton(bar, text=f"×{s}", value=s, variable=self.scale, command=self._refresh_models)
                        for s in (2, 4)]
        for r in self.r_scale:
            r.pack(side="left", padx=(0, 6))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=12)
        ttk.Label(bar, text="Model").pack(side="left", padx=(0, 6))
        self.c_model = ttk.Combobox(bar, textvariable=self.model_var, state="readonly", width=38)
        self.c_model.pack(side="left")
        self.b_browse = ttk.Button(bar, text="Browse…", command=self.ask_model)
        self.b_browse.pack(side="left", padx=(6, 0))

        bar2 = ttk.Frame(self, padding=(12, 4, 12, 10))
        bar2.pack(fill="x")
        ttk.Checkbutton(bar2, variable=self.demo,
                        text="Demo mode: shrink the image first, then measure PSNR against the original"
                        ).pack(side="left")
        self.b_save = ttk.Button(bar2, text="Save result…", command=self.ask_save, state="disabled")
        self.b_save.pack(side="right")
        self.b_run = ttk.Button(bar2, text="Upscale", style="Accent.TButton", command=self.run, state="disabled")
        self.b_run.pack(side="right", padx=(0, 8))
        ttk.Spinbox(bar2, from_=1, to=os.cpu_count() or 1, textvariable=self.threads, width=4, state="readonly"
                    ).pack(side="right", padx=(0, 18))
        ttk.Label(bar2, text="CPU threads").pack(side="right", padx=(0, 6))

        self.view = SplitView(self, on_view=lambda z: self.zoom_lbl.configure(text=f"Zoom {z * 100:.0f}%"))
        self.view.pack(fill="both", expand=True)

        zb = ttk.Frame(self, padding=(12, 6))
        zb.pack(fill="x")
        ttk.Button(zb, text="Fit", command=self.view.fit).pack(side="left")
        for z in (1, 2, 4):
            ttk.Button(zb, text=f"{z * 100}%", command=lambda z=z: self.view.zoom_to(z)).pack(side="left", padx=(6, 0))
        self.zoom_lbl = ttk.Label(zb, text="Zoom –", width=11)
        self.zoom_lbl.pack(side="left", padx=12)
        ttk.Label(zb, text="Wheel: zoom · Drag: pan · Drag the divider (or ← →) to compare",
                  style="Hint.TLabel").pack(side="left")

        sb = ttk.Frame(self, padding=(12, 4, 12, 8))
        sb.pack(fill="x")
        self.progress = ttk.Progressbar(sb, length=180, maximum=1.0)
        self.progress.pack(side="right")
        self.metrics = ttk.Label(sb, text="", style="Metric.TLabel")
        self.metrics.pack(side="right", padx=12)
        self.status = ttk.Label(sb, text="Ready")
        self.status.pack(side="left")

        r = self.root
        r.bind("<Control-o>", lambda e: self.ask_open())
        r.bind("<Control-s>", lambda e: self.ask_save())
        r.bind("<Return>", lambda e: self.run())
        r.bind("<KeyPress-f>", lambda e: self.view.fit())
        for k, z in (("1", 1), ("2", 2), ("4", 4)):
            r.bind(f"<KeyPress-{k}>", lambda e, z=z: self.view.zoom_to(z))
        r.bind("<KeyPress-plus>", lambda e: self.view.zoom_to(self.view.z * 1.25))
        r.bind("<KeyPress-equal>", lambda e: self.view.zoom_to(self.view.z * 1.25))
        r.bind("<KeyPress-minus>", lambda e: self.view.zoom_to(self.view.z * 0.8))

    # --- models
    def _refresh_models(self):
        s = self.scale.get()
        self.choices = [(lab, p) for lab, p, sc in self.models if sc == s]
        self.c_model["values"] = [lab for lab, _ in self.choices]
        if self.choices:
            self.c_model.current(0)  # best validation PSNR-Y for this scale
        else:
            self.model_var.set("")
        self.status.configure(text=f"Model: {self._model_path() or 'none found — use Browse…'}")

    def _model_path(self):
        return dict(self.choices).get(self.model_var.get())

    def ask_model(self):
        p = filedialog.askopenfilename(title="Choose an EdgeSR checkpoint", initialdir=RESULTS,
                                       filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")])
        if not p:
            return
        try:
            s = load_checkpoint(p).scale
        except Exception as e:  # noqa: BLE001 - any bad file is reported, not raised
            messagebox.showerror("Not an EdgeSR checkpoint", f"{p}\n\n{type(e).__name__}: {e}")
            return
        label = f"Custom · {Path(p).parent.name}/{Path(p).name}"
        self.models.insert(0, (label, Path(p), s))
        self.scale.set(s)
        self._refresh_models()

    # --- image I/O
    def ask_open(self):
        if self.busy:
            return
        p = filedialog.askopenfilename(title="Open an image", filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff"), ("All files", "*.*")])
        if p:
            self.open_image(p)

    def open_image(self, path):
        try:
            img = Image.open(path)
            img.load()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Cannot open image", f"{path}\n\n{type(e).__name__}: {e}")
            return
        self.image, self.image_path, self.result = img.convert("RGB"), Path(path), None
        w, h = self.image.size
        self.view.set_images(self.image, labels=(f"Input  {w}×{h}", ""))
        self.metrics.configure(text="")
        self.progress["value"] = 0
        self.status.configure(text=f"{self.image_path.name} · {w}×{h} — press Upscale (Enter)")
        self._set_busy(False)

    def ask_save(self):
        if self.busy or not self.result:
            return
        s = self.result["scale"]
        p = filedialog.asksaveasfilename(title="Save the EdgeSR result", defaultextension=".png",
                                         initialfile=f"{self.image_path.stem}_edgesr_x{s}.png",
                                         filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("WebP", "*.webp")])
        if p:
            self.result["sr"].save(p, quality=95)
            self.status.configure(text=f"Saved {p}")

    # --- run
    def run(self):
        if self.busy or not self.image:
            return
        path = self._model_path()
        if not path:
            messagebox.showwarning("No model", "No checkpoint for this scale. Use Browse… to pick one.")
            return
        demo, threads, img, s = self.demo.get(), self.threads.get(), self.image, self.scale.get()
        w, h = img.size
        if not demo and w * h * s * s / 1e6 > BIG_OUTPUT_MP and not messagebox.askyesno(
                "Large output", f"The result will be {w * s}×{h * s} ({w * h * s * s / 1e6:.0f} MP) "
                                f"and may take a while on CPU. Continue?"):
            return
        self._set_busy(True)
        what = f"shrinking ×{s}, then upscaling" if demo else f"upscaling {w}×{h} → {w * s}×{h * s}"
        self.status.configure(text=f"Working: {what} with {threads} thread(s)…")
        self.metrics.configure(text="")

        def work():
            try:
                if path not in self.cache:
                    self.cache[path] = load_checkpoint(path)
                self.q.put(("done", run_job(self.cache[path], img, demo, threads,
                                            lambda f: self.q.put(("progress", f)))))
            except Exception as e:  # noqa: BLE001 - shown in the GUI
                self.q.put(("error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "progress":
                    self.progress["value"] = val
                elif kind == "done":
                    self._show(val)
                else:
                    self._set_busy(False)
                    self.status.configure(text="Failed")
                    messagebox.showerror("Upscaling failed", val)
        except queue.Empty:
            pass
        self.after(50, self._poll)

    def _show(self, r):
        self.result = r
        self._set_busy(False)
        s, (lw, lh) = r["scale"], r["lr_size"]
        self.view.set_images(r["bicubic"], r["sr"], (f"Bicubic ×{s}", f"EdgeSR ×{s}"))
        src = f"original shrunk to {lw}×{lh}" if "psnr_sr" in r else f"{lw}×{lh}"
        self.status.configure(text=f"{src} → {lw * s}×{lh * s} · EdgeSR {r['ms_sr']:.0f} ms · bicubic "
                                   f"{r['ms_bic']:.0f} ms · {r['threads']} thread(s) · {r['params']:,} params")
        if "psnr_sr" in r:
            gain = r["psnr_sr"] - r["psnr_bic"]
            self.metrics.configure(text=f"PSNR-Y  bicubic {r['psnr_bic']:.2f} dB   EdgeSR {r['psnr_sr']:.2f} dB  "
                                        f"({gain:+.2f} dB)")

    def _set_busy(self, busy):
        self.busy = busy
        idle = "disabled" if busy else "normal"
        for wdg in (self.b_open, self.b_browse, *self.r_scale):
            wdg.configure(state=idle)
        self.c_model.configure(state="disabled" if busy else "readonly")
        self.b_run.configure(state="disabled" if busy or not self.image else "normal")
        self.b_save.configure(state="normal" if self.result and not busy else "disabled")
        self.root.configure(cursor="watch" if busy else "")


def main():
    if sys.platform == "win32":
        try:  # crisp text and 1 image pixel = 1 screen pixel at 100 % zoom
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    root.title("EdgeSR — Lightweight Super-Resolution")
    root.geometry("1280x820")
    root.minsize(900, 600)
    App(root, sys.argv[1] if len(sys.argv) > 1 else None)
    root.mainloop()


if __name__ == "__main__":
    main()
