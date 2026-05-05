#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import math
import os
import queue
import random
import re
import threading
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Optional

import cv2
import numpy as np
from PIL import Image
import subprocess
import tempfile

# ---------------------------------------------------------------------------
# GPU backend — CuPy with transparent CPU fallback
# ---------------------------------------------------------------------------
# All heavy NumPy math goes through `xp` (either cupy or numpy).
# cv2.cuda ops are used when a CUDA device is present.
# Set DISABLE_GPU=1 in env to force CPU mode for debugging.
# ---------------------------------------------------------------------------

def _init_gpu() -> Tuple[object, bool]:
    """Return (array_module, has_gpu). Tries CuPy first, falls back to NumPy."""
    if os.environ.get("DISABLE_GPU", "0") == "1":
        return np, False
    try:
        import cupy as cp
        cp.zeros(1)          # trigger init / catch "no device" error
        device = cp.cuda.Device(0)
        mem_gb = device.mem_info[1] / 1024**3
        print(f"[GPU] Using CuPy on device 0 — {mem_gb:.1f} GB VRAM")
        return cp, True
    except Exception as e:
        print(f"[GPU] CuPy unavailable ({e}), using CPU NumPy")
        return np, False

xp, HAS_GPU = _init_gpu()

def _has_cv2_cuda() -> bool:
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False

HAS_CV2_CUDA = _has_cv2_cuda()
if HAS_CV2_CUDA:
    print("[GPU] cv2.cuda available — OpenCV ops will use GPU")

def to_xp(arr: np.ndarray) -> object:
    """Send a numpy array to GPU if available."""
    if HAS_GPU and not isinstance(arr, xp.ndarray):
        return xp.asarray(arr)
    return arr

def to_np(arr) -> np.ndarray:
    """Pull array back to CPU numpy (no-op if already numpy)."""
    if HAS_GPU and hasattr(arr, 'get'):
        return arr.get()
    return np.asarray(arr)

def xp_clamp01(a) -> object:
    return xp.clip(a, 0.0, 1.0)

def xp_to_uint8(a) -> np.ndarray:
    return to_np(xp.clip(a, 0, 255).astype(xp.uint8))

# cv2.cuda wrappers — fall back to regular cv2 when not available
def gpu_gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if HAS_CV2_CUDA and sigma > 0:
        ksize = int(6 * sigma + 1) | 1   # odd kernel
        gf = cv2.cuda.createGaussianFilter(img.dtype, img.dtype, (ksize, ksize), sigma)
        g = cv2.cuda_GpuMat()
        g.upload(img)
        out = cv2.cuda_GpuMat()
        gf.apply(g, out)
        return out.download()
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

def gpu_warp_affine(img: np.ndarray, M: np.ndarray, dsize: Tuple[int,int],
                    flags=cv2.INTER_LINEAR, border_val=(0,0,0,0)) -> np.ndarray:
    if HAS_CV2_CUDA:
        g = cv2.cuda_GpuMat(); g.upload(img)
        out = cv2.cuda.warpAffine(g, M, dsize, flags=flags,
                                   borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=border_val)
        return out.download()
    return cv2.warpAffine(img, M, dsize, flags=flags,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)

def gpu_warp_perspective(img: np.ndarray, H: np.ndarray, dsize: Tuple[int,int],
                          flags=cv2.INTER_LINEAR, border_val=(0,0,0,0)) -> np.ndarray:
    if HAS_CV2_CUDA:
        g = cv2.cuda_GpuMat(); g.upload(img)
        out = cv2.cuda.warpPerspective(g, H, dsize, flags=flags,
                                        borderMode=cv2.BORDER_CONSTANT,
                                        borderValue=border_val)
        return out.download()
    return cv2.warpPerspective(img, H, dsize, flags=flags,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=border_val)

def gpu_remap(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray,
              interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT,
              border_val=(0,0,0,0)) -> np.ndarray:
    if HAS_CV2_CUDA:
        g = cv2.cuda_GpuMat(); g.upload(img)
        gx = cv2.cuda_GpuMat(); gx.upload(map_x)
        gy = cv2.cuda_GpuMat(); gy.upload(map_y)
        out = cv2.cuda_GpuMat()
        cv2.cuda.remap(g, gx, gy, interp, out, border, border_val)
        return out.download()
    return cv2.remap(img, map_x, map_y, interpolation=interp,
                      borderMode=border, borderValue=border_val)


@dataclass
class SampleMeta:
    sample_id: str
    class_id: int
    class_name: str
    source_svg: str
    split: str
    domain: str
    canvas_size: int
    bbox_xyxy: Tuple[int, int, int, int]
    visible_fraction: float
    polygon_points_px: List[Tuple[int, int]]
    params: Dict[str, float]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


def to_uint8(img: np.ndarray) -> np.ndarray:
    return np.clip(img, 0, 255).astype(np.uint8)


def io_bytes(b: bytes):
    import io
    return io.BytesIO(b)


def parse_svg_aspect(svg_path: Path) -> float:
    """Return width/height aspect ratio while respecting viewBox if present."""
    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()

        view_box = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if view_box:
            vals = re.split(r"[\s,]+", view_box.strip())
            if len(vals) == 4:
                _, _, w, h = map(float, vals)
                if w > 0 and h > 0:
                    return w / h

        def _parse_dim(v: Optional[str]) -> Optional[float]:
            if not v:
                return None
            m = re.match(r"\s*([0-9]*\.?[0-9]+)", v)
            return float(m.group(1)) if m else None

        w = _parse_dim(root.attrib.get("width"))
        h = _parse_dim(root.attrib.get("height"))
        if w and h and w > 0 and h > 0:
            return w / h
    except Exception:
        pass
    return 1.0


def render_svg_to_png(svg_path: Path, out_png: Path, max_side: int) -> None:
    """
    Render one SVG to a PNG file at the given max_side resolution,
    preserving aspect ratio.  Called once per unique SVG during pre-render.
    """
    aspect = parse_svg_aspect(svg_path)
    if aspect >= 1.0:
        out_w = max_side
        out_h = max(8, int(round(max_side / max(aspect, 1e-6))))
    else:
        out_h = max_side
        out_w = max(8, int(round(max_side * aspect)))
    cmd = [
        "rsvg-convert", str(svg_path),
        "-o", str(out_png),
        "-w", str(out_w),
        "-h", str(out_h),
    ]
    subprocess.run(cmd, capture_output=True, check=True)


def load_cached_rgba(png_path: Path) -> np.ndarray:
    """
    Load a pre-rendered PNG from disk as an RGBA numpy array.
    cv2.imread is ~10-20x faster than rsvg-convert for the same pixel data.
    """
    img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to load cached PNG: {png_path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    # cv2 loads as BGRA -> convert to RGBA
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img.astype(np.uint8)


def apply_svg_compression_degradation(
    rgba: np.ndarray,
    quality_min: int,
    quality_max: int,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulate JPEG-style compression artifacts on the SVG render itself,
    before any compositing.  Operates only on the RGB channels; alpha is
    preserved so the mask stays clean.

    Randomly picks a mode:
      'jpeg'    – real JPEG roundtrip at random quality
      'mosaic'  – pixelate then upscale (classic over-compressed look)
      'both'    – pixelate first, then JPEG
    """
    mode = random.choices(
        ["jpeg", "mosaic", "both"],
        weights=[0.50, 0.25, 0.25],
        k=1,
    )[0]

    rgb   = rgba[..., :3].copy()
    alpha = rgba[..., 3]
    h, w  = rgb.shape[:2]
    params: Dict[str, float] = {
        "svg_compression_mode": float({"jpeg": 0, "mosaic": 1, "both": 2}[mode])
    }

    quality = random.randint(quality_min, quality_max)
    params["svg_jpeg_quality"] = float(quality)

    if mode in ("mosaic", "both"):
        block = random.randint(2, 8)
        small_w = max(1, w // block)
        small_h = max(1, h // block)
        rgb = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_NEAREST)
        params["svg_mosaic_block"] = float(block)
    else:
        params["svg_mosaic_block"] = 0.0

    if mode in ("jpeg", "both"):
        ok, enc = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    rgba_out = np.dstack([rgb, alpha])
    return rgba_out, params


def alpha_mask_from_rgba(rgba: np.ndarray, threshold: int = 8) -> np.ndarray:
    return (rgba[..., 3] >= threshold).astype(np.uint8) * 255


def bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return (0, 0, 0, 0)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def visible_fraction(mask: np.ndarray) -> float:
    return float((mask > 0).mean())


def discover_assets(input_dir: Path) -> Dict[str, List[Path]]:
    svgs = sorted(input_dir.rglob("*.svg"))
    if not svgs:
        raise FileNotFoundError(f"No SVG files found under: {input_dir}")

    root_svgs = [p for p in svgs if p.parent == input_dir]
    if root_svgs:
        assets: Dict[str, List[Path]] = {}
        for p in root_svgs:
            assets.setdefault(p.stem, []).append(p)
        return assets

    assets: Dict[str, List[Path]] = {}
    for p in svgs:
        assets.setdefault(p.parent.name, []).append(p)
    return assets


def make_low_frequency_field(h: int, w: int, scale: int = 64) -> np.ndarray:
    """Low-frequency noise field — computed on GPU if available."""
    sh = max(2, h // scale)
    sw = max(2, w // scale)
    # Generate on CPU (tiny array), upscale on GPU
    small = np.random.rand(sh, sw).astype(np.float32)
    # Upscale with cv2 (handles GPU path internally via gpu_gaussian_blur)
    field = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    sigma = max(1.0, scale / 3)
    field = gpu_gaussian_blur(field, sigma)
    field -= field.min()
    mx = field.max()
    if mx > 0:
        field /= mx
    return field


# ---------------------------------------------------------------------------
# Perspective: simulate looking at object on a flat surface from varying
# camera heights and lateral angles (oblique viewing).
# ---------------------------------------------------------------------------

def camera_height_perspective(
    rgba: np.ndarray,
    mask: np.ndarray,
    tilt_deg: float,
    pan_deg: float,
    fov_deg: float = 50.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Simulate looking at a flat object (lying on paper/table/seafloor) from
    a camera that is tilted `tilt_deg` degrees from vertical (0 = top-down,
    90 = horizontal) and rotated `pan_deg` degrees around the vertical axis.

    This produces realistic foreshortening: the far edge shrinks, the near
    edge is wider, just like looking at a sticker on paper from an angle.
    """
    h, w = rgba.shape[:2]
    if h < 4 or w < 4:
        return rgba, mask, {"cam_tilt_deg": 0.0, "cam_pan_deg": 0.0}

    tilt_rad = math.radians(max(0.0, min(tilt_deg, 75.0)))
    pan_rad = math.radians(pan_deg)

    # Focal length from FoV
    fov_rad = math.radians(fov_deg)
    f = (max(h, w) / 2.0) / math.tan(fov_rad / 2.0)

    # Camera sits above the center of the image
    cam_height = f  # 1 focal-length above object plane

    # 4 corners of the source image in object-plane coords (centered)
    hw, hh = w / 2.0, h / 2.0
    src_corners = np.float32([
        [-hw, -hh],
        [ hw, -hh],
        [ hw,  hh],
        [-hw,  hh],
    ])

    # Rotate each corner around the pan axis, then tilt
    cos_p, sin_p = math.cos(pan_rad), math.sin(pan_rad)
    cos_t, sin_t = math.cos(tilt_rad), math.sin(tilt_rad)

    dst_pts = []
    for (ox, oy) in src_corners:
        # Rotate around vertical axis by pan
        rx = ox * cos_p - oy * sin_p
        ry = ox * sin_p + oy * cos_p

        # Tilt: the y coordinate gets foreshortened (camera tilts along x-axis)
        # 3D point: (rx, ry, 0)
        # After tilt rotation around X-axis:
        world_x = rx
        world_y = ry * cos_t
        world_z = ry * sin_t  # z lifts up for far points

        # Project with pinhole camera at (0, 0, cam_height) looking down
        denom = cam_height - world_z
        if abs(denom) < 1e-3:
            denom = 1e-3
        proj_x = f * world_x / denom
        proj_y = f * world_y / denom
        dst_pts.append([proj_x, proj_y])

    dst = np.float32(dst_pts)

    # Shift so all coords are positive
    min_xy = dst.min(axis=0)
    max_xy = dst.max(axis=0)
    dst -= min_xy
    out_w = max(4, int(math.ceil(max_xy[0] - min_xy[0])))
    out_h = max(4, int(math.ceil(max_xy[1] - min_xy[1])))

    src_pts = np.float32([
        [0,   0],
        [w-1, 0],
        [w-1, h-1],
        [0,   h-1],
    ])
    H = cv2.getPerspectiveTransform(src_pts, dst)
    rgba_out = gpu_warp_perspective(
        rgba, H, (out_w, out_h),
        flags=cv2.INTER_LINEAR, border_val=(0, 0, 0, 0),
    )
    mask_out = gpu_warp_perspective(
        mask, H, (out_w, out_h),
        flags=cv2.INTER_NEAREST, border_val=0,
    )
    return rgba_out, mask_out, {
        "cam_tilt_deg": tilt_deg,
        "cam_pan_deg": pan_deg,
        "cam_fov_deg": fov_deg,
    }


def make_banner_weave_texture(h: int, w: int, thread_pitch_px: float, weave_depth: float) -> np.ndarray:
    """
    Woven vinyl-banner fabric texture — heavy trig computed on GPU via xp.
    Returns float32 CPU ndarray in [-weave_depth, +weave_depth].
    """
    # Build coordinate grids on GPU
    yy = xp.arange(h, dtype=xp.float32)[:, None] * xp.ones((1, w), dtype=xp.float32)
    xx = xp.ones((h, 1), dtype=xp.float32) * xp.arange(w, dtype=xp.float32)[None, :]

    pitch = max(thread_pitch_px, 1.0)
    angle_deg = random.uniform(-3.0, 3.0)
    angle_rad = math.radians(angle_deg)
    cos_a, sin_a = float(math.cos(angle_rad)), float(math.sin(angle_rad))

    u =  xx * cos_a + yy * sin_a
    v = -xx * sin_a + yy * cos_a

    two_pi = float(2.0 * math.pi)
    warp = xp.cos((u / pitch) * two_pi)
    weft = xp.cos((v / pitch) * two_pi)
    mask_w = (warp > 0.0).astype(xp.float32)
    weave  = warp * mask_w + weft * (1.0 - mask_w)

    sheen_angle  = random.uniform(30, 60)
    sheen_rad    = math.radians(sheen_angle)
    sheen_proj   = xx * float(math.cos(sheen_rad)) + yy * float(math.sin(sheen_rad))
    sheen_pitch  = random.uniform(max(h, w) * 0.25, max(h, w) * 0.7)
    sheen_raw    = xp.sin((sheen_proj / sheen_pitch) * two_pi)

    # Blur the sheen on CPU (cv2 doesn't accept CuPy arrays)
    sheen_np = to_np(sheen_raw).astype(np.float32)
    sheen_np = cv2.GaussianBlur(sheen_np, (0, 0), sigmaX=pitch * 1.5, sigmaY=pitch * 1.5)
    sheen = to_xp(sheen_np)

    texture = (weave * 0.7 + sheen * 0.3) * weave_depth
    return to_np(texture).astype(np.float32)


def apply_vinyl_surface(
    rgb: np.ndarray,
    mask: np.ndarray,
    banner_prob: float = 0.65,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Apply vinyl material surface effect.
    With probability `banner_prob` applies a woven vinyl-banner look
    (thread texture + directional sheen + slight desaturation/warmth).
    Otherwise applies the original smooth cast-vinyl/sticker look.
    """
    h, w = rgb.shape[:2]
    img = rgb.astype(np.float32) / 255.0
    m = (mask > 0).astype(np.float32)[..., None]
    params: Dict[str, float] = {"vinyl_applied": 1.0}

    is_banner = random.random() < banner_prob
    params["vinyl_is_banner"] = 1.0 if is_banner else 0.0

    if is_banner:
        # --- Vinyl banner material ---
        # Banners absorb more light and are slightly warm + desaturated
        sat        = random.uniform(0.82, 0.96)   # banner ink reads less saturated
        contrast   = random.uniform(0.88, 1.00)
        brightness = random.uniform(0.90, 1.02)
        warm_tint  = np.array([random.uniform(1.00, 1.04),   # R slightly boosted
                                random.uniform(0.97, 1.01),   # G neutral
                                random.uniform(0.90, 0.97)],  # B pulled back
                               dtype=np.float32)

        lum = img.mean(axis=2, keepdims=True)
        img = lum + (img - lum) * sat
        img = img * warm_tint[None, None, :]
        img = (img - 0.5) * contrast + 0.5
        img = img * brightness

        # Woven thread texture
        thread_pitch = random.uniform(3.5, 9.0)
        weave_depth  = random.uniform(0.05, 0.14)
        weave = make_banner_weave_texture(h, w, thread_pitch, weave_depth)
        img = img + weave[..., None] * m

        # Fine grain from ink micro-texture
        grain_std = random.uniform(0.004, 0.012)
        grain = np.random.normal(0.0, grain_std, img.shape).astype(np.float32)
        img = img + grain * m

        # Slight softening (banner print is not as sharp as digital)
        sigma = random.uniform(0.2, 0.7)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)

        params.update({
            "vinyl_saturation":  sat,
            "vinyl_contrast":    contrast,
            "vinyl_brightness":  brightness,
            "vinyl_blur_sigma":  sigma,
            "banner_thread_pitch": thread_pitch,
            "banner_weave_depth":  weave_depth,
            "banner_grain_std":    grain_std,
        })

    else:
        # --- Smooth cast vinyl / gloss sticker ---
        sat        = random.uniform(0.94, 1.02)
        contrast   = random.uniform(0.96, 1.05)
        brightness = random.uniform(0.98, 1.03)

        lf    = make_low_frequency_field(h, w, scale=random.randint(40, 96))
        lf    = (lf - 0.5) * random.uniform(0.02, 0.05)
        grain = np.random.normal(0.0, random.uniform(0.002, 0.008), size=img.shape).astype(np.float32)
        gloss = make_low_frequency_field(h, w, scale=random.randint(72, 160))
        gloss = (gloss - 0.5) * random.uniform(0.015, 0.05)

        lum = img.mean(axis=2, keepdims=True)
        img = lum + (img - lum) * sat
        img = (img - 0.5) * contrast + 0.5
        img = img * brightness
        img = img + (lf[..., None] + grain + gloss[..., None]) * m

        if random.random() < 0.7:
            sigma = random.uniform(0.1, 0.5)
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        else:
            sigma = 0.0

        params.update({
            "vinyl_saturation":  sat,
            "vinyl_contrast":    contrast,
            "vinyl_brightness":  brightness,
            "vinyl_blur_sigma":  sigma,
            "banner_thread_pitch": 0.0,
            "banner_weave_depth":  0.0,
            "banner_grain_std":    0.0,
        })

    img = clamp01(img)
    out = (img * 255.0).astype(np.uint8)
    out = np.where(m > 0, out, rgb)   # only affect masked pixels
    return out, params


def rotate_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, angle_deg: float
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = rgba.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    rgba_out = gpu_warp_affine(
        rgba, M, (new_w, new_h),
        flags=cv2.INTER_LINEAR, border_val=(0, 0, 0, 0),
    )
    mask_out = gpu_warp_affine(
        mask, M, (new_w, new_h),
        flags=cv2.INTER_NEAREST, border_val=0,
    )
    return rgba_out, mask_out


def uniform_scale_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, scale: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    h, w = rgba.shape[:2]
    new_w = max(4, int(round(w * scale)))
    new_h = max(4, int(round(h * scale)))
    rgba_out = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_out = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return rgba_out, mask_out, {"uniform_scale": scale}


def skew_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, skew_x: float, skew_y: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    h, w = rgba.shape[:2]
    M = np.array([[1, skew_x, 0], [skew_y, 1, 0]], dtype=np.float32)
    corners = np.array([[0,0,1],[w,0,1],[w,h,1],[0,h,1]]).T
    transformed = M @ corners
    min_x, min_y = transformed.min(axis=1)
    max_x, max_y = transformed.max(axis=1)
    out_w = max(4, int(np.ceil(max_x - min_x)))
    out_h = max(4, int(np.ceil(max_y - min_y)))
    M[0, 2] = -min_x
    M[1, 2] = -min_y
    rgba_out = gpu_warp_affine(rgba, M, (out_w, out_h), flags=cv2.INTER_LINEAR,
                               border_val=(0,0,0,0))
    mask_out = gpu_warp_affine(mask, M, (out_w, out_h), flags=cv2.INTER_NEAREST,
                               border_val=0)
    return rgba_out, mask_out, {"skew_x": skew_x, "skew_y": skew_y}


def anisotropic_scale_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, scale_x: float, scale_y: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    h, w = rgba.shape[:2]
    new_w = max(4, int(round(w * scale_x)))
    new_h = max(4, int(round(h * scale_y)))
    rgba_out = cv2.resize(rgba, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    mask_out = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    return rgba_out, mask_out, {"scale_x": scale_x, "scale_y": scale_y}


def apply_motion_blur(
    rgb: np.ndarray, mask: np.ndarray, angle: float, kernel_size: int
) -> Tuple[np.ndarray, Dict[str, float]]:
    if kernel_size < 3:
        return rgb, {"motion_blur_angle": 0.0, "motion_blur_size": 0}
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    center = kernel_size // 2
    angle_rad = np.deg2rad(angle)
    for i in range(kernel_size):
        offset = i - center
        x = int(round(center + offset * np.cos(angle_rad)))
        y = int(round(center + offset * np.sin(angle_rad)))
        if 0 <= x < kernel_size and 0 <= y < kernel_size:
            kernel[y, x] = 1.0
    if kernel.sum() > 0:
        kernel /= kernel.sum()
    img = rgb.astype(np.float32)
    blurred = cv2.filter2D(img, -1, kernel)
    m = (mask > 0).astype(np.float32)[..., None]
    result = blurred * m + img * (1.0 - m)
    return to_uint8(result), {"motion_blur_angle": angle, "motion_blur_size": kernel_size}


def perspective_warp_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, strength: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    h, w = rgba.shape[:2]
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dx = w * strength
    dy = h * strength
    dst = src.copy()
    dst += np.float32([
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
        [random.uniform(-dx, dx), random.uniform(-dy, dy)],
    ])
    min_xy = dst.min(axis=0)
    max_xy = dst.max(axis=0)
    out_w = max(4, int(math.ceil(max_xy[0] - min_xy[0] + 1)))
    out_h = max(4, int(math.ceil(max_xy[1] - min_xy[1] + 1)))
    dst_shifted = dst - min_xy
    H = cv2.getPerspectiveTransform(src, dst_shifted)
    rgba_out = gpu_warp_perspective(rgba, H, (out_w, out_h), flags=cv2.INTER_LINEAR,
                                    border_val=(0,0,0,0))
    mask_out = gpu_warp_perspective(mask, H, (out_w, out_h), flags=cv2.INTER_NEAREST,
                                    border_val=0)
    return rgba_out, mask_out, {"perspective_strength": strength}


def sine_displacement_map(
    h: int, w: int, amp_x: float, amp_y: float
) -> Tuple[np.ndarray, np.ndarray]:
    yy, xx = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    fx1 = random.uniform(1.0, 3.0)
    fy1 = random.uniform(0.7, 2.5)
    fx2 = random.uniform(0.5, 2.0)
    fy2 = random.uniform(1.0, 3.5)
    ph1 = random.uniform(0, 2 * math.pi)
    ph2 = random.uniform(0, 2 * math.pi)
    dx = (
        np.sin((yy / max(1.0, h - 1)) * math.pi * fx1 + ph1)
        + 0.6 * np.sin((xx / max(1.0, w - 1)) * math.pi * fx2 + ph2)
    ) * amp_x
    dy = (
        np.sin((xx / max(1.0, w - 1)) * math.pi * fy1 + ph2)
        + 0.6 * np.sin((yy / max(1.0, h - 1)) * math.pi * fy2 + ph1)
    ) * amp_y
    return xx + dx.astype(np.float32), yy + dy.astype(np.float32)


def remap_rgba_and_mask(
    rgba: np.ndarray, mask: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    rgba_out = gpu_remap(rgba, map_x, map_y, interp=cv2.INTER_LINEAR,
                          border=cv2.BORDER_CONSTANT, border_val=(0,0,0,0))
    mask_out = gpu_remap(mask, map_x, map_y, interp=cv2.INTER_NEAREST,
                          border=cv2.BORDER_CONSTANT, border_val=0)
    return rgba_out, mask_out


def add_specular_highlights(
    rgb: np.ndarray, mask: np.ndarray
) -> Tuple[np.ndarray, Dict[str, float]]:
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    m = (mask > 0).astype(np.float32)[..., None]
    strength = random.uniform(0.04, 0.16)
    field = make_low_frequency_field(h, w, scale=random.randint(48, 128))
    threshold = random.uniform(0.72, 0.88)
    spec = np.clip((field - threshold) / max(1e-6, 1.0 - threshold), 0.0, 1.0)
    spec = cv2.GaussianBlur(spec, (0, 0), sigmaX=random.uniform(3, 10), sigmaY=random.uniform(3, 10))
    spec = spec[..., None] * strength
    img = img + spec * m
    return to_uint8(clamp01(img) * 255.0), {"specular_strength": strength}


# ---------------------------------------------------------------------------
# Light reflections: glint streaks on smooth/vinyl surfaces (air domain)
# ---------------------------------------------------------------------------

def add_light_reflections(
    rgb: np.ndarray, mask: np.ndarray
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Simulate light reflections from overhead fluorescent/LED lighting on a
    smooth sticker or vinyl surface.  Produces one or two soft streaks that
    run roughly perpendicular to the light source direction.
    """
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    m = (mask > 0).astype(np.float32)[..., None]

    num_streaks = random.randint(1, 3)
    total_strength = 0.0

    for _ in range(num_streaks):
        streak = np.zeros((h, w), dtype=np.float32)

        # Random streak axis (direction light "smears")
        streak_angle = random.uniform(0, math.pi)
        cos_a, sin_a = math.cos(streak_angle), math.sin(streak_angle)

        # Project each pixel onto the perpendicular axis to get "position along streak"
        yy, xx = np.mgrid[0:h, 0:w]
        # Perpendicular to streak direction
        proj = xx * (-sin_a) + yy * cos_a

        # Streak center (position along perpendicular axis)
        proj_min, proj_max = proj.min(), proj.max()
        center_proj = random.uniform(proj_min + 0.1 * (proj_max - proj_min),
                                      proj_max - 0.1 * (proj_max - proj_min))

        # Gaussian falloff perpendicular to streak
        width_sigma = random.uniform(0.04, 0.18) * max(h, w)
        dist = proj - center_proj
        streak = np.exp(-0.5 * (dist / max(width_sigma, 1.0)) ** 2).astype(np.float32)

        # Also fade along the streak axis so it doesn't span the whole image
        proj_along = xx * cos_a + yy * sin_a
        along_min, along_max = proj_along.min(), proj_along.max()
        along_center = random.uniform(along_min + 0.1 * (along_max - along_min),
                                       along_max - 0.1 * (along_max - along_min))
        along_sigma = random.uniform(0.2, 0.7) * max(h, w)
        streak *= np.exp(-0.5 * ((proj_along - along_center) / max(along_sigma, 1.0)) ** 2)

        # Slight blur for realism
        streak = cv2.GaussianBlur(streak, (0, 0), sigmaX=random.uniform(2, 8))

        strength = random.uniform(0.06, 0.22)
        total_strength += strength

        # Tint: reflections are usually near-white or slightly warm/cool
        tint = np.array([
            random.uniform(0.92, 1.0),
            random.uniform(0.92, 1.0),
            random.uniform(0.92, 1.0),
        ], dtype=np.float32)

        # Feather the object mask slightly so the reflection fades at edges
        # rather than cutting off hard at the silhouette boundary
        m_feathered = cv2.GaussianBlur(m[:, :, 0], (0, 0), sigmaX=3.0, sigmaY=3.0)[..., None]
        m_feathered = np.clip(m_feathered, 0.0, 1.0)

        img += streak[..., None] * tint * strength * m_feathered

    img = clamp01(img)
    return to_uint8(img * 255.0), {
        "light_reflection_streaks": float(num_streaks),
        "light_reflection_strength": total_strength,
    }


# ---------------------------------------------------------------------------
# Caustics: realistic underwater caustic light patterns
# ---------------------------------------------------------------------------

def make_caustic_field(h: int, w: int) -> np.ndarray:
    """
    Caustic light field via superimposed sine waves — computed on GPU via xp.
    Returns a [0,1] float32 CPU ndarray.
    """
    # Normalised coordinate grids on GPU
    xn = xp.arange(w, dtype=xp.float32)[None, :] / max(w - 1, 1)   # (1, W)
    yn = xp.arange(h, dtype=xp.float32)[:, None] / max(h - 1, 1)   # (H, 1)

    num_waves = random.randint(8, 18)
    field = xp.zeros((h, w), dtype=xp.float32)

    pi = float(math.pi)
    for _ in range(num_waves):
        angle = random.uniform(0, 2 * pi)
        freq  = random.uniform(4.0, 18.0)
        phase = random.uniform(0, 2 * pi)
        amp   = random.uniform(0.5, 1.5)
        kx    = float(math.cos(angle) * freq * pi)
        ky    = float(math.sin(angle) * freq * pi)
        field += amp * (xp.sin(kx * xn + ky * yn + phase) + 1.0) / 2.0

    mx = float(field.max())
    if mx > 1e-6:
        field /= mx

    threshold = random.uniform(0.40, 0.65)
    denom = max(1.0 - threshold, 1e-6)
    caustic = xp.clip((field - threshold) / denom, 0.0, 1.0)
    caustic = caustic ** random.uniform(0.8, 2.5)

    # Blur on CPU (cv2 doesn't accept CuPy arrays directly)
    caustic_np = to_np(caustic).astype(np.float32)
    sigma = random.uniform(1.0, max(1.5, min(h, w) * 0.008))
    caustic_np = cv2.GaussianBlur(caustic_np, (0, 0), sigmaX=sigma, sigmaY=sigma)

    mx2 = caustic_np.max()
    if mx2 > 1e-6:
        caustic_np /= mx2
    return caustic_np.astype(np.float32)


def apply_caustics(
    rgb: np.ndarray,
    strength_min: float = 0.08,
    strength_max: float = 0.28,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Overlay caustic light patterns on the full image (background + object).
    Caustics in real underwater scenes fall on everything in the scene.
    """
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]

    caustic = make_caustic_field(h, w)

    strength = random.uniform(strength_min, strength_max)

    # Caustics are typically warm-white to yellow-green
    tint = np.array([
        random.uniform(0.85, 1.00),
        random.uniform(0.88, 1.00),
        random.uniform(0.50, 0.80),
    ], dtype=np.float32)

    img += caustic[..., None] * tint * strength
    img = clamp01(img)

    return to_uint8(img * 255.0), {
        "caustic_strength": strength,
        "caustic_tint_r": float(tint[0]),
        "caustic_tint_g": float(tint[1]),
        "caustic_tint_b": float(tint[2]),
    }


def apply_air_look(
    rgb: np.ndarray,
    mask: np.ndarray,
    shadow_prob: float,
    blur_prob: float,
    noise_prob: float,
    specular_prob: float,
    reflection_prob: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    params: Dict[str, float] = {"air_effect_applied": 1.0}

    wb = np.array([
        random.uniform(0.96, 1.08),
        random.uniform(0.96, 1.05),
        random.uniform(0.94, 1.08),
    ], dtype=np.float32)[None, None, :]
    exposure = random.uniform(0.92, 1.10)
    contrast = random.uniform(0.96, 1.08)
    img = img * wb
    img = img * exposure
    img = (img - 0.5) * contrast + 0.5
    params["air_exposure"] = exposure
    params["air_contrast"] = contrast

    if random.random() < shadow_prob:
        grad = make_low_frequency_field(h, w, scale=random.randint(80, 180))
        shadow = 1.0 - grad[..., None] * random.uniform(0.06, 0.22)
        img = img * shadow
        params["air_shadow"] = 1.0
    else:
        params["air_shadow"] = 0.0

    if random.random() < blur_prob:
        sigma = random.uniform(0.15, 0.9)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        params["air_blur_sigma"] = sigma
    else:
        params["air_blur_sigma"] = 0.0

    if random.random() < noise_prob:
        noise_std = random.uniform(0.002, 0.012)
        img += np.random.normal(0.0, noise_std, img.shape).astype(np.float32)
        params["air_noise_std"] = noise_std
    else:
        params["air_noise_std"] = 0.0

    img = clamp01(img)
    rgb_out = to_uint8(img * 255.0)

    # Light reflections on smooth surface
    if random.random() < reflection_prob:
        rgb_out, p_refl = add_light_reflections(rgb_out, mask)
        params.update(p_refl)
        params["air_reflection_applied"] = 1.0
    else:
        params["light_reflection_streaks"] = 0.0
        params["light_reflection_strength"] = 0.0
        params["air_reflection_applied"] = 0.0

    if random.random() < specular_prob:
        rgb_out, p = add_specular_highlights(rgb_out, mask)
        params.update(p)
        params["air_specular_applied"] = 1.0
    else:
        params["air_specular_applied"] = 0.0
        params["specular_strength"] = 0.0

    return rgb_out, params


def apply_underwater_look(
    rgb: np.ndarray,
    mask: np.ndarray,
    extreme_blue_prob: float,
    caustics_prob: float,
    caustics_strength_min: float,
    caustics_strength_max: float,
    particles_prob: float,
    refract_prob: float,
    specular_prob: float,
    blur_sigma_prob: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    img = rgb.astype(np.float32) / 255.0
    h, w = img.shape[:2]
    params: Dict[str, float] = {"underwater_effect_applied": 1.0}

    extreme_blue = random.random() < extreme_blue_prob

    if extreme_blue:
        red_att = random.uniform(0.25, 0.55)
        green_att = random.uniform(0.65, 0.90)
        blue_gain = random.uniform(1.05, 1.25)
    else:
        red_att = random.uniform(0.45, 0.86)
        green_att = random.uniform(0.80, 1.0)
        blue_gain = random.uniform(0.92, 1.08)

    img[..., 0] *= red_att
    img[..., 1] *= green_att
    img[..., 2] *= blue_gain
    params["uw_red_att"] = red_att
    params["uw_green_att"] = green_att
    params["uw_blue_gain"] = blue_gain
    params["uw_extreme_blue"] = 1.0 if extreme_blue else 0.0

    if extreme_blue:
        haze = random.uniform(0.05, 0.18)
        haze_color = np.array([0.15, 0.35, 0.65], dtype=np.float32)
    else:
        haze = random.uniform(0.03, 0.14)
        haze_color = np.array([0.20, 0.45, 0.55], dtype=np.float32)

    contrast = random.uniform(0.82, 0.96)
    img = (img - 0.5) * contrast + 0.5
    img = img * (1.0 - haze) + haze * haze_color
    params["uw_haze"] = haze
    params["uw_contrast"] = contrast

    if random.random() < blur_sigma_prob:
        sigma = random.uniform(0.25, 1.2)
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
        params["uw_blur_sigma"] = sigma
    else:
        params["uw_blur_sigma"] = 0.0

    if random.random() < particles_prob:
        num = random.randint(12, 110)
        out = img.copy()
        for _ in range(num):
            cx = random.randint(0, w - 1)
            cy = random.randint(0, h - 1)
            rad = random.randint(1, max(1, int(min(h, w) * 0.008)))
            val = random.uniform(0.60, 1.00)
            cv2.circle(out, (cx, cy), rad, (val, val, val), thickness=-1, lineType=cv2.LINE_AA)
        alpha = random.uniform(0.01, 0.04)
        img = img * (1.0 - alpha) + out * alpha
        params["uw_particles_alpha"] = alpha
    else:
        params["uw_particles_alpha"] = 0.0

    if random.random() < refract_prob:
        amp = random.uniform(0.1, 0.3)
        map_x, map_y = sine_displacement_map(h, w, amp_x=amp, amp_y=amp)
        img_np = to_np(img).astype(np.float32)
        img_np = gpu_remap(img_np, map_x, map_y, interp=cv2.INTER_LINEAR,
                            border=cv2.BORDER_REFLECT, border_val=0)
        img = to_xp(img_np) if HAS_GPU else img_np
        params["uw_refract_amp"] = amp
    else:
        params["uw_refract_amp"] = 0.0

    img = clamp01(img)
    rgb_out = to_uint8(img * 255.0)

    # Apply caustics AFTER colour grading so they show the right hue
    if random.random() < caustics_prob:
        rgb_out, p_caus = apply_caustics(rgb_out, caustics_strength_min, caustics_strength_max)
        params.update(p_caus)
        params["uw_caustics"] = 1.0
    else:
        params["uw_caustics"] = 0.0
        params["caustic_strength"] = 0.0
        params["caustic_tint_r"] = 0.0
        params["caustic_tint_g"] = 0.0
        params["caustic_tint_b"] = 0.0

    if random.random() < specular_prob:
        rgb_out, p = add_specular_highlights(rgb_out, mask)
        params.update(p)
        params["uw_specular_applied"] = 1.0
    else:
        params["uw_specular_applied"] = 0.0
        params["specular_strength"] = 0.0

    return rgb_out, params


def jpegish_roundtrip(
    rgb: np.ndarray, quality_min: int = 72, quality_max: int = 98
) -> Tuple[np.ndarray, int]:
    q = random.randint(quality_min, quality_max)
    ok, enc = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), q],
    )
    if not ok:
        return rgb, q
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB), q


def mask_to_external_polygon(
    mask: np.ndarray, epsilon_ratio: float = 0.002
) -> List[Tuple[int, int]]:
    filled = mask.copy()
    h, w = filled.shape[:2]
    flood = filled.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    filled = cv2.bitwise_or(filled, holes)
    contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    eps = max(1.0, peri * epsilon_ratio)
    approx = cv2.approxPolyDP(cnt, eps, True)
    pts = [(int(p[0][0]), int(p[0][1])) for p in approx]
    if len(pts) < 3:
        pts = [(int(p[0][0]), int(p[0][1])) for p in cnt[:, 0:1, :]]
    dedup: List[Tuple[int, int]] = []
    for pt in pts:
        if not dedup or dedup[-1] != pt:
            dedup.append(pt)
    if len(dedup) >= 2 and dedup[0] == dedup[-1]:
        dedup = dedup[:-1]
    return dedup if len(dedup) >= 3 else []


def polygon_to_yolo_seg_line(
    class_id: int, points_px: Sequence[Tuple[int, int]], width: int, height: int
) -> str:
    coords: List[str] = [str(class_id)]
    for x, y in points_px:
        xn = min(max(x / max(1, width - 1), 0.0), 1.0)
        yn = min(max(y / max(1, height - 1), 0.0), 1.0)
        coords.append(f"{xn:.6f}")
        coords.append(f"{yn:.6f}")
    return " ".join(coords)


def composite_rgb_over_bg(fg_rgba: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    fg = fg_rgba.astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    alpha = fg[..., 3:4] / 255.0
    out = fg[..., :3] * alpha + bg * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)


def place_on_canvas(
    rgba: np.ndarray, mask: np.ndarray, canvas_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = rgba.shape[:2]
    if h > canvas_size or w > canvas_size:
        return rgba, mask
    canvas_rgba = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    canvas_mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    max_y = canvas_size - h
    max_x = canvas_size - w
    y_offset = random.randint(0, max_y) if max_y > 0 else 0
    x_offset = random.randint(0, max_x) if max_x > 0 else 0
    canvas_rgba[y_offset:y_offset + h, x_offset:x_offset + w] = rgba
    canvas_mask[y_offset:y_offset + h, x_offset:x_offset + w] = mask
    return canvas_rgba, canvas_mask


def generate_one_cutout(
    png_path: Path,
    class_name: str,
    class_id: int,
    canvas_size: int,
    underwater_prob: float,
    underwater_effect_prob: float,
    air_effect_prob: float,
    white_bg_prob: float,
    scale_prob: float,
    vinyl_prob: float,
    rotation_prob: float,
    skew_prob: float,
    anisotropic_scale_prob: float,
    perspective_prob: float,
    cam_height_perspective_prob: float,
    ripple_prob: float,
    motion_blur_prob: float,
    jpeg_prob: float,
    air_shadow_prob: float,
    air_blur_prob: float,
    air_noise_prob: float,
    air_specular_prob: float,
    air_reflection_prob: float,
    uw_extreme_blue_prob: float,
    uw_caustics_prob: float,
    uw_caustics_strength_min: float,
    uw_caustics_strength_max: float,
    uw_particles_prob: float,
    uw_refract_prob: float,
    uw_specular_prob: float,
    uw_blur_sigma_prob: float,
    svg_compression_prob: float,
    svg_compression_quality_min: int,
    svg_compression_quality_max: int,
    vinyl_banner_prob: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]], SampleMeta]:
    rgba = load_cached_rgba(png_path)

    # Optional compression degradation on the raw SVG render
    p0: Dict[str, float] = {
        "svg_compression_applied": 0.0,
        "svg_compression_mode": -1.0,
        "svg_jpeg_quality": -1.0,
        "svg_mosaic_block": 0.0,
    }
    if random.random() < svg_compression_prob:
        rgba, p0 = apply_svg_compression_degradation(
            rgba, svg_compression_quality_min, svg_compression_quality_max
        )
        p0["svg_compression_applied"] = 1.0

    mask = alpha_mask_from_rgba(rgba)

    rgb = rgba[..., :3]
    p1: Dict[str, float] = {
        "vinyl_applied": 0.0,
        "vinyl_saturation": 1.0,
        "vinyl_contrast": 1.0,
        "vinyl_brightness": 1.0,
        "vinyl_blur_sigma": 0.0,
        "vinyl_is_banner": 0.0,
        "banner_thread_pitch": 0.0,
        "banner_weave_depth": 0.0,
        "banner_grain_std": 0.0,
    }
    if random.random() < vinyl_prob:
        rgb, p1 = apply_vinyl_surface(rgb, mask, banner_prob=vinyl_banner_prob)
    rgba = np.dstack([rgb, mask])

    p2: Dict[str, float] = {
        "rotation_applied": 0.0,
        "angle_deg": 0.0,
    }

    # --- Rotation: full 360 with higher probability ---
    if random.random() < rotation_prob:
        # Bias toward common orientations but allow full circle
        mode = random.choices(
            ["small", "quarter", "any"],
            weights=[0.35, 0.30, 0.35],
            k=1,
        )[0]
        if mode == "small":
            angle = random.uniform(-25, 25)
        elif mode == "quarter":
            angle = random.choice([0, 90, 180, 270]) + random.uniform(-8, 8)
        else:
            angle = random.uniform(0, 360)
        rgba, mask = rotate_rgba_and_mask(rgba, mask, angle)
        p2["rotation_applied"] = 1.0
        p2["angle_deg"] = angle

    # --- Uniform scale: wider range, heavier tails ---
    if random.random() < scale_prob:
        # Bucket weights: micro, tiny, small, med, large, oversized
        scale_buckets = ["micro", "tiny", "small", "med", "large", "oversized"]
        scale_weights = [0.05, 0.12, 0.40, 0.28, 0.10, 0.05]
        choice = random.choices(scale_buckets, weights=scale_weights, k=1)[0]

        if choice == "micro":
            target_fraction = random.uniform(0.01, 0.025)
        elif choice == "tiny":
            target_fraction = random.uniform(0.025, 0.07)
        elif choice == "small":
            target_fraction = random.uniform(0.07, 0.22)
        elif choice == "med":
            target_fraction = random.uniform(0.22, 0.45)
        elif choice == "large":
            target_fraction = random.uniform(0.45, 0.75)
        else:  # oversized
            target_fraction = random.uniform(0.75, 1.0)

        h_cur, w_cur = rgba.shape[:2]
        current_max_dim = max(h_cur, w_cur)
        target_size = canvas_size * target_fraction
        scale = target_size / max(current_max_dim, 1)

        rgba, mask, p_scale = uniform_scale_rgba_and_mask(rgba, mask, scale)
        p2.update(p_scale)
        p2["target_fraction"] = target_fraction
        p2["scale_applied"] = 1.0
        p2["scale_choice"] = {"micro": 0, "tiny": 1, "small": 2, "med": 3, "large": 4, "oversized": 5}[choice]
    else:
        p2["uniform_scale"] = 1.0
        p2["target_fraction"] = -1.0
        p2["scale_applied"] = 0.0
        p2["scale_choice"] = -1.0

    # --- Camera-height perspective (replaces simple skew for viewing-angle effect) ---
    if random.random() < cam_height_perspective_prob:
        # tilt=0 → top-down; tilt=55 → quite oblique (paper viewed from side)
        tilt = random.uniform(5, 55)
        pan = random.uniform(0, 360)
        fov = random.uniform(35, 70)
        rgba, mask, p_cam = camera_height_perspective(rgba, mask, tilt, pan, fov)
        p2.update(p_cam)
        p2["cam_perspective_applied"] = 1.0
    else:
        p2["cam_tilt_deg"] = 0.0
        p2["cam_pan_deg"] = 0.0
        p2["cam_fov_deg"] = 0.0
        p2["cam_perspective_applied"] = 0.0

    if random.random() < skew_prob:
        skew_x = random.uniform(-0.2, 0.2)
        skew_y = random.uniform(-0.2, 0.2)
        rgba, mask, p_skew = skew_rgba_and_mask(rgba, mask, skew_x, skew_y)
        p2.update(p_skew)
        p2["skew_applied"] = 1.0
    else:
        p2["skew_x"] = 0.0
        p2["skew_y"] = 0.0
        p2["skew_applied"] = 0.0

    if random.random() < anisotropic_scale_prob:
        scale_x = random.uniform(0.75, 1.35)
        scale_y = random.uniform(0.75, 1.35)
        rgba, mask, p_scale_aniso = anisotropic_scale_rgba_and_mask(rgba, mask, scale_x, scale_y)
        p2.update(p_scale_aniso)
        p2["anisotropic_scale_applied"] = 1.0
    else:
        p2["scale_x"] = 1.0
        p2["scale_y"] = 1.0
        p2["anisotropic_scale_applied"] = 0.0

    if random.random() < perspective_prob:
        persp_strength = random.uniform(0.01, 0.10)
        rgba, mask, p_persp = perspective_warp_rgba_and_mask(rgba, mask, persp_strength)
        p2.update(p_persp)
        p2["perspective_applied"] = 1.0
    else:
        p2["perspective_strength"] = 0.0
        p2["perspective_applied"] = 0.0

    if random.random() < ripple_prob:
        h_r, w_r = rgba.shape[:2]
        amp_x = random.uniform(0.0, max(1.0, w_r * 0.015))
        amp_y = random.uniform(0.0, max(1.0, h_r * 0.02))
        map_x, map_y = sine_displacement_map(h_r, w_r, amp_x=amp_x, amp_y=amp_y)
        rgba, mask = remap_rgba_and_mask(rgba, mask, map_x, map_y)
        p2["ripple_amp_x"] = amp_x
        p2["ripple_amp_y"] = amp_y
        p2["ripple_applied"] = 1.0
    else:
        p2["ripple_amp_x"] = 0.0
        p2["ripple_amp_y"] = 0.0
        p2["ripple_applied"] = 0.0

    rgba, mask = place_on_canvas(rgba, mask, canvas_size)

    h_c, w_c = rgba.shape[:2]
    if random.random() < white_bg_prob:
        bg_rgb = np.full((h_c, w_c, 3), 255, dtype=np.uint8)
        bg_mode = "white"
    else:
        bg_rgb = np.zeros((h_c, w_c, 3), dtype=np.uint8)
        bg_mode = "black"

    base_rgb = composite_rgb_over_bg(rgba, bg_rgb)

    domain = "underwater" if random.random() < underwater_prob else "air"
    alpha = rgba[..., 3]

    if domain == "underwater":
        if random.random() < underwater_effect_prob:
            rgb2, p4 = apply_underwater_look(
                base_rgb, alpha,
                extreme_blue_prob=uw_extreme_blue_prob,
                caustics_prob=uw_caustics_prob,
                caustics_strength_min=uw_caustics_strength_min,
                caustics_strength_max=uw_caustics_strength_max,
                particles_prob=uw_particles_prob,
                refract_prob=uw_refract_prob,
                specular_prob=uw_specular_prob,
                blur_sigma_prob=uw_blur_sigma_prob,
            )
        else:
            rgb2 = base_rgb
            p4 = {
                "underwater_effect_applied": 0.0,
                "uw_red_att": 1.0, "uw_green_att": 1.0, "uw_blue_gain": 1.0,
                "uw_extreme_blue": 0.0, "uw_haze": 0.0, "uw_contrast": 1.0,
                "uw_caustics": 0.0, "caustic_strength": 0.0,
                "caustic_tint_r": 0.0, "caustic_tint_g": 0.0, "caustic_tint_b": 0.0,
                "uw_blur_sigma": 0.0, "uw_particles_alpha": 0.0,
                "uw_refract_amp": 0.0, "uw_specular_applied": 0.0, "specular_strength": 0.0,
            }
    else:
        if random.random() < air_effect_prob:
            rgb2, p4 = apply_air_look(
                base_rgb, alpha,
                shadow_prob=air_shadow_prob,
                blur_prob=air_blur_prob,
                noise_prob=air_noise_prob,
                specular_prob=air_specular_prob,
                reflection_prob=air_reflection_prob,
            )
        else:
            rgb2 = base_rgb
            p4 = {
                "air_effect_applied": 0.0,
                "air_exposure": 1.0, "air_contrast": 1.0, "air_shadow": 0.0,
                "air_blur_sigma": 0.0, "air_noise_std": 0.0,
                "air_specular_applied": 0.0, "specular_strength": 0.0,
                "air_reflection_applied": 0.0,
                "light_reflection_streaks": 0.0, "light_reflection_strength": 0.0,
            }

    if random.random() < motion_blur_prob:
        blur_angle = random.uniform(0, 360)
        blur_size = random.choice([1, 3])
        rgb2, p_blur = apply_motion_blur(rgb2, alpha, blur_angle, blur_size)
        p4.update(p_blur)
        p4["motion_blur_applied"] = 1.0
    else:
        p4["motion_blur_angle"] = 0.0
        p4["motion_blur_size"] = 0
        p4["motion_blur_applied"] = 0.0

    p5: Dict[str, float] = {"white_bg": 1.0 if bg_mode == "white" else 0.0}
    if random.random() < jpeg_prob:
        rgb2, q = jpegish_roundtrip(rgb2)
        p5["jpeg_quality"] = float(q)
        p5["jpeg_applied"] = 1.0
    else:
        p5["jpeg_quality"] = -1.0
        p5["jpeg_applied"] = 0.0

    final_mask = alpha_mask_from_rgba(rgba)
    polygon = mask_to_external_polygon(final_mask)
    bbox = bbox_from_mask(final_mask)

    meta = SampleMeta(
        sample_id="",
        class_id=class_id,
        class_name=class_name,
        source_svg=str(png_path),
        split="",
        domain=domain,
        canvas_size=canvas_size,
        bbox_xyxy=bbox,
        visible_fraction=visible_fraction(final_mask),
        polygon_points_px=polygon,
        params={**p0, **p1, **p2, **p4, **p5},
    )
    return rgb2, final_mask, polygon, meta


def build_tasks(
    class_names: List[str],
    png_cache: Dict[str, List[Path]],
    class_to_id: Dict[str, int],
    num_per_class: int,
    train_split: float,
    seed: int,
) -> List[Dict[str, object]]:
    rng = random.Random(seed)
    tasks: List[Dict[str, object]] = []
    for class_name in class_names:
        class_id = class_to_id[class_name]
        png_list = png_cache[class_name]
        for i in range(num_per_class):
            sample_id = f"{class_name}_{i:06d}"
            split = "train" if (train_split >= 1.0 or rng.random() < train_split) else "val"
            tasks.append({
                "sample_id": sample_id,
                "class_name": class_name,
                "class_id": class_id,
                "split": split,
                "png_candidates": [str(p) for p in png_list],
                "seed": seed + class_id * 10_000_000 + i,
            })
    return tasks


def process_one_task(
    task: Dict[str, object], params: Dict[str, object]
) -> Tuple[bool, str, Optional[Dict[str, object]]]:
    try:
        seed = int(task["seed"])
        random.seed(seed)
        np.random.seed(seed % (2**32 - 1))

        png_path = Path(random.choice(task["png_candidates"]))
        class_name = str(task["class_name"])
        class_id = int(task["class_id"])
        split = str(task["split"])
        sample_id = str(task["sample_id"])

        best = None
        for _ in range(int(params["max_tries"])):
            rgb, mask, polygon, meta = generate_one_cutout(
                png_path=png_path,
                class_name=class_name,
                class_id=class_id,
                canvas_size=int(params["canvas_size"]),
                underwater_prob=float(params["underwater_prob"]),
                underwater_effect_prob=float(params["underwater_effect_prob"]),
                air_effect_prob=float(params["air_effect_prob"]),
                white_bg_prob=float(params["white_bg_prob"]),
                scale_prob=float(params["scale_prob"]),
                vinyl_prob=float(params["vinyl_prob"]),
                rotation_prob=float(params["rotation_prob"]),
                skew_prob=float(params["skew_prob"]),
                anisotropic_scale_prob=float(params["anisotropic_scale_prob"]),
                perspective_prob=float(params["perspective_prob"]),
                cam_height_perspective_prob=float(params["cam_height_perspective_prob"]),
                ripple_prob=float(params["ripple_prob"]),
                motion_blur_prob=float(params["motion_blur_prob"]),
                jpeg_prob=float(params["jpeg_prob"]),
                air_shadow_prob=float(params["air_shadow_prob"]),
                air_blur_prob=float(params["air_blur_prob"]),
                air_noise_prob=float(params["air_noise_prob"]),
                air_specular_prob=float(params["air_specular_prob"]),
                air_reflection_prob=float(params["air_reflection_prob"]),
                uw_extreme_blue_prob=float(params["uw_extreme_blue_prob"]),
                uw_caustics_prob=float(params["uw_caustics_prob"]),
                uw_caustics_strength_min=float(params["uw_caustics_strength_min"]),
                uw_caustics_strength_max=float(params["uw_caustics_strength_max"]),
                uw_particles_prob=float(params["uw_particles_prob"]),
                uw_refract_prob=float(params["uw_refract_prob"]),
                uw_specular_prob=float(params["uw_specular_prob"]),
                uw_blur_sigma_prob=float(params["uw_blur_sigma_prob"]),
                svg_compression_prob=float(params["svg_compression_prob"]),
                svg_compression_quality_min=int(params["svg_compression_quality_min"]),
                svg_compression_quality_max=int(params["svg_compression_quality_max"]),
                vinyl_banner_prob=float(params["vinyl_banner_prob"]),
            )
            if meta.visible_fraction >= float(params["min_visible_frac"]) and len(polygon) >= 3:
                best = (rgb, mask, polygon, meta)
                break
            best = (rgb, mask, polygon, meta)

        if best is None:
            return False, f"failed {sample_id}", None

        rgb, mask, polygon, meta = best
        meta.sample_id = sample_id
        meta.split = split

        out_root = Path(str(params["output"]))
        ds_images = out_root / "dataset" / "images" / split / class_name
        ds_labels = out_root / "dataset" / "labels" / split / class_name
        gen_masks = out_root / "gen" / "masks" / class_name
        gen_meta = out_root / "gen" / "meta" / class_name
        for d in (ds_images, ds_labels, gen_masks, gen_meta):
            ensure_dir(d)

        image_path = ds_images / f"{sample_id}.png"
        label_path = ds_labels / f"{sample_id}.txt"
        mask_path = gen_masks / f"{sample_id}.png"
        meta_path = gen_meta / f"{sample_id}.json"

        Image.fromarray(rgb, mode="RGB").save(image_path)
        Image.fromarray(mask, mode="L").save(mask_path)
        label_line = polygon_to_yolo_seg_line(class_id, polygon, rgb.shape[1], rgb.shape[0])

        with open(label_path, "w", encoding="utf-8") as f:
            f.write(label_line + "\n")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(asdict(meta), f, indent=2)

        return True, sample_id, {
            "sample_id": sample_id,
            "split": split,
            "class_name": class_name,
            "class_id": class_id,
            "image": str(image_path.relative_to(out_root / "dataset")),
            "label": str(label_path.relative_to(out_root / "dataset")),
            "mask": str(mask_path.relative_to(out_root)),
            "meta": str(meta_path.relative_to(out_root)),
        }
    except Exception as e:
        return False, f"{task.get('sample_id', 'unknown')}: {e}", None


def natural_keys(text: str):
    return [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", text)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate YOLO-seg-ready synthetic emoji crops from SVGs."
    )
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-per-class", type=int, default=1000)
    p.add_argument("--canvas-size", type=int, default=1280)
    p.add_argument("--render-size", type=int, default=1024)

    p.add_argument("--underwater-prob", type=float, default=0.75)
    p.add_argument("--underwater-effect-prob", type=float, default=1.0)
    p.add_argument("--air-effect-prob", type=float, default=0.5)
    p.add_argument("--white-bg-prob", type=float, default=1.0)
    p.add_argument("--scale-prob", type=float, default=1.0)
    p.add_argument("--vinyl-prob", type=float, default=1.0)

    # Rotation: default to full 360 with high probability
    p.add_argument("--rotation-prob", type=float, default=1.0)

    p.add_argument("--skew-prob", type=float, default=0.1)
    p.add_argument("--anisotropic-scale-prob", type=float, default=0.05)
    p.add_argument("--perspective-prob", type=float, default=0.05)

    # Camera-height perspective (oblique viewing angle)
    p.add_argument("--cam-height-perspective-prob", type=float, default=0.45,
                   help="Probability of simulating oblique camera viewing angle (paper/seafloor view).")

    p.add_argument("--ripple-prob", type=float, default=0.05)
    p.add_argument("--motion-blur-prob", type=float, default=0.05)
    p.add_argument("--jpeg-prob", type=float, default=0.05)

    p.add_argument("--air-shadow-prob", type=float, default=0.15)
    p.add_argument("--air-blur-prob", type=float, default=0.25)
    p.add_argument("--air-noise-prob", type=float, default=0.1)
    p.add_argument("--air-specular-prob", type=float, default=1.0)

    # Light reflections on smooth surfaces (air domain)
    p.add_argument("--air-reflection-prob", type=float, default=0.55,
                   help="Probability of adding light reflection streaks (air domain).")

    p.add_argument("--uw-extreme-blue-prob", type=float, default=0.5)

    # Caustics: higher default prob, tunable strength range
    p.add_argument("--uw-caustics-prob", type=float, default=0.70,
                   help="Probability of applying caustics in underwater domain.")
    p.add_argument("--uw-caustics-strength-min", type=float, default=0.10,
                   help="Minimum caustic overlay strength.")
    p.add_argument("--uw-caustics-strength-max", type=float, default=0.55,
                   help="Maximum caustic overlay strength.")

    p.add_argument("--uw-particles-prob", type=float, default=0.55)
    p.add_argument("--uw-refract-prob", type=float, default=0.35)
    p.add_argument("--uw-specular-prob", type=float, default=1.0)
    p.add_argument("--uw-blur-sigma-prob", type=float, default=0.0)

    # SVG-level compression degradation
    p.add_argument("--svg-compression-prob", type=float, default=0.15,
                   help="Probability of applying JPEG/mosaic compression to the SVG render.")
    p.add_argument("--svg-compression-quality-min", type=int, default=15,
                   help="Minimum JPEG quality for SVG compression degradation.")
    p.add_argument("--svg-compression-quality-max", type=int, default=75,
                   help="Maximum JPEG quality for SVG compression degradation.")

    # Vinyl banner vs smooth vinyl split
    p.add_argument("--vinyl-banner-prob", type=float, default=0.85,
                   help="When vinyl is applied, probability it is a woven banner vs smooth sticker.")

    p.add_argument("--train-split", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--min-visible-frac", type=float, default=0.004)
    p.add_argument("--max-tries", type=int, default=10)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    p.add_argument("--no-overwrite", action="store_true", default=False,
                   help="If set, abort if the output directory already contains a dataset "
                        "instead of wiping and regenerating it. Default is to overwrite.")
    p.add_argument("--chunksize", type=int, default=16)
    return p.parse_args()


def main() -> None:
    import shutil
    import time
    t_start = time.perf_counter()
    args = parse_args()
    assets = discover_assets(args.input)
    class_names = sorted(assets.keys(), key=natural_keys)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}

    out_root = args.output
    dataset_dir = out_root / "dataset"
    gen_dir     = out_root / "gen"

    if dataset_dir.exists() or gen_dir.exists():
        if args.no_overwrite:
            print(f"[ABORT] Output already exists at {out_root} and --no-overwrite is set.")
            return
        print(f"[INFO] Removing existing output at {out_root} ...")
        if dataset_dir.exists():
            shutil.rmtree(dataset_dir)
        if gen_dir.exists():
            # Wipe gen/ subdirs but preserve svg_cache so SVGs don't need re-rendering
            for sub in gen_dir.iterdir():
                if sub.name == "svg_cache":
                    continue
                if sub.is_dir():
                    shutil.rmtree(sub)
                else:
                    sub.unlink()
        print("[INFO] Removed (svg_cache preserved). Regenerating from scratch.")

    ensure_dir(out_root / "gen" / "masks")
    ensure_dir(out_root / "gen" / "meta")

    active_splits = ["train"] if args.train_split >= 1.0 else ["train", "val"]
    for split in active_splits:
        for class_name in class_names:
            ensure_dir(out_root / "dataset" / "images" / split / class_name)
            ensure_dir(out_root / "dataset" / "labels" / split / class_name)

    with open(out_root / "gen" / "classes.json", "w", encoding="utf-8") as f:
        json.dump({"class_to_id": class_to_id, "classes": class_names}, f, indent=2)

    with open(out_root / "dataset" / "data.yaml", "w", encoding="utf-8") as f:
        train_paths = [f"images/train/{name}" for name in class_names]
        f.write(f"path: {str((out_root / 'dataset').resolve())}\n")
        f.write(f"train: {json.dumps(train_paths)}\n")
        if args.train_split < 1.0:
            val_paths = [f"images/val/{name}" for name in class_names]
            f.write(f"val: {json.dumps(val_paths)}\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"names: {json.dumps(class_names)}\n")

    # ------------------------------------------------------------------
    # Pre-render phase: one rsvg-convert per unique SVG, parallelised.
    # Workers then read cheap PNGs instead of calling rsvg-convert each time.
    # ------------------------------------------------------------------
    cache_dir = out_root / "gen" / "svg_cache"
    ensure_dir(cache_dir)

    # Collect every unique SVG path across all classes
    all_svgs: List[Path] = sorted({p for paths in assets.values() for p in paths})
    svg_to_png: Dict[str, Path] = {}

    def _render_one(svg_path: Path) -> Tuple[str, Path]:
        safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", svg_path.stem)
        # include a short hash so colliding stems from different dirs don't clobber each other
        import hashlib
        h = hashlib.md5(str(svg_path).encode()).hexdigest()[:8]
        out_png = cache_dir / f"{safe_name}_{h}.png"
        if not out_png.exists():
            render_svg_to_png(svg_path, out_png, args.render_size)
        return str(svg_path), out_png

    print(f"[Pre-render] Rendering {len(all_svgs)} unique SVG(s) at {args.render_size}px ...")
    render_workers = min(args.workers, len(all_svgs))
    with concurrent.futures.ThreadPoolExecutor(max_workers=render_workers) as tex:
        futs = {tex.submit(_render_one, svg): svg for svg in all_svgs}
        for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            svg_str, png_path = fut.result()
            svg_to_png[svg_str] = png_path
            if i % 10 == 0 or i == len(all_svgs):
                print(f"  [{i}/{len(all_svgs)}] rendered")
    print("[Pre-render] Done.")

    # Build per-class PNG candidate lists (parallel to the old svg_candidates lists)
    png_cache: Dict[str, List[Path]] = {
        class_name: [svg_to_png[str(p)] for p in svg_list]
        for class_name, svg_list in assets.items()
    }

    tasks = build_tasks(class_names, png_cache, class_to_id, args.num_per_class, args.train_split, args.seed)
    params = {
        "output": str(out_root),
        "canvas_size": args.canvas_size,
        "render_size": args.render_size,
        "underwater_prob": args.underwater_prob,
        "underwater_effect_prob": args.underwater_effect_prob,
        "air_effect_prob": args.air_effect_prob,
        "white_bg_prob": args.white_bg_prob,
        "scale_prob": args.scale_prob,
        "vinyl_prob": args.vinyl_prob,
        "rotation_prob": args.rotation_prob,
        "skew_prob": args.skew_prob,
        "anisotropic_scale_prob": args.anisotropic_scale_prob,
        "perspective_prob": args.perspective_prob,
        "cam_height_perspective_prob": args.cam_height_perspective_prob,
        "ripple_prob": args.ripple_prob,
        "motion_blur_prob": args.motion_blur_prob,
        "jpeg_prob": args.jpeg_prob,
        "air_shadow_prob": args.air_shadow_prob,
        "air_blur_prob": args.air_blur_prob,
        "air_noise_prob": args.air_noise_prob,
        "air_specular_prob": args.air_specular_prob,
        "air_reflection_prob": args.air_reflection_prob,
        "uw_extreme_blue_prob": args.uw_extreme_blue_prob,
        "uw_caustics_prob": args.uw_caustics_prob,
        "uw_caustics_strength_min": args.uw_caustics_strength_min,
        "uw_caustics_strength_max": args.uw_caustics_strength_max,
        "uw_particles_prob": args.uw_particles_prob,
        "uw_refract_prob": args.uw_refract_prob,
        "uw_specular_prob": args.uw_specular_prob,
        "uw_blur_sigma_prob": args.uw_blur_sigma_prob,
        "svg_compression_prob": args.svg_compression_prob,
        "svg_compression_quality_min": args.svg_compression_quality_min,
        "svg_compression_quality_max": args.svg_compression_quality_max,
        "vinyl_banner_prob": args.vinyl_banner_prob,
        "min_visible_frac": args.min_visible_frac,
        "max_tries": args.max_tries,
    }

    total = len(tasks)
    done = 0
    ok_count = 0
    manifest_items: List[Dict[str, object]] = []

    print(f"Generating {total} samples with {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
        future_to_task = {
            executor.submit(process_one_task, task, params): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            done += 1
            success, message, item = future.result()
            if success:
                ok_count += 1
                if item is not None:
                    manifest_items.append(item)
            else:
                print(f"[ERROR] {message}")
            if done % 100 == 0 or done == total:
                print(f"[{done}/{total}] complete, success={ok_count}")
                gc.collect()

    manifest_items = sorted(manifest_items, key=lambda x: natural_keys(str(x["sample_id"])))
    manifest = {
        "num_classes": len(class_names),
        "classes": class_names,
        "num_per_class": args.num_per_class,
        "total_samples_requested": total,
        "total_samples_written": ok_count,
        "canvas_size": args.canvas_size,
        "render_size": args.render_size,
        **{k: v for k, v in params.items() if k != "output"},
        "items": manifest_items,
    }
    with open(out_root / "gen" / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done. Wrote {ok_count}/{total} samples to {out_root}")

    elapsed = time.perf_counter() - t_start
    h = int(elapsed // 3600)
    m = int((elapsed % 3600) // 60)
    s = elapsed % 60
    if h > 0:
        print(f"Total time: {h}h {m}m {s:.1f}s")
    elif m > 0:
        print(f"Total time: {m}m {s:.1f}s")
    else:
        print(f"Total time: {s:.1f}s")


if __name__ == "__main__":
    main()