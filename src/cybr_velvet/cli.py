"""Invisible Presence obsidian velvet micro-pile memory film.

Powered by ``cybr-grass``:
  - Hybrid seamless wall-to-wall SDF-sculpted velvet gallery floor + 44,000 fine
    1.4-1.8 mm 3D foreground micro-pile fibers concentrated in the macro zone
  - 72 Hz viscoelastic lodging memory with 9 anatomical barefoot SDF prints + S-curved drag ribbon
  - Standalone binary ``.ply`` preview export (``--export-ply``)
  - Optional CybrVybe RT + DLSS 4.5 Ray Reconstruction rendering (``--adapter``)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import cybr_grass
from cybr_grass import (
    AUDIO_RATE,
    apply_cinema_halation,
    apply_gallery_reverb,
    encode_muxed_video,
    export_ply,
    master_audio,
    pack_cybrvybe_nodes,
    ring_indices,
    unit,
)
from cybr_grass.export import CYBRVYBE_META_BASE, _CHUNK_HEADER, _CYBRVYBE_TOTAL_SLOTS, _write_chunk

STAGE_VERSION = 6
SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)

FPS = 24
DURATION_S = 12.0
TOTAL_FRAMES = int(round(FPS * DURATION_S))  # 288
PREROLL_FRAMES = 6

# Foreground 3D micro-pile macro zone (layered seamlessly over wall-to-wall velvet floor).
CARPET_HALF_X_M = 0.94
CARPET_Z0_M = -2.90
CARPET_Z1_M = 1.42
N_FIBERS = 44000  # 44,000 * 12 = 528,000 <= CYBRVYBE_META_BASE (530,000)

RECOVERY_TAU_S = 14.0
MOON_DIR = (0.8810, 0.4590, -0.1120)

# 9 anatomical barefoot strides (x_m, z_m, yaw_rad, is_right, t_land_s) — mirrored bit-for-bit in grass_microdetail.glsl.
# Shifted -0.50 m north so foreground prints sit cleanly north of legacy Spot 2 shroud (z = 1.15..2.55).
FOOTSTEPS: tuple[tuple[float, float, float, bool, float], ...] = (
    ( 0.12,  0.78, -0.06, True,  0.55),
    (-0.18,  0.34,  0.08, False, 1.30),
    ( 0.02, -0.16, -0.04, True,  2.05),
    (-0.10, -0.68,  0.07, False, 2.80),
    ( 0.08, -1.18, -0.04, True,  3.55),
    (-0.02, -1.66,  0.05, False, 4.30),
    ( 0.16, -2.12, -0.03, True,  5.05),
    ( 0.08, -2.56,  0.04, False, 5.80),
    ( 0.26, -2.98, -0.02, True,  6.55),
)

LOOKDEV_SHOTS = ("stillness_first_step", "drag_macro", "corridor_hero", "exhale_fade")
CINEMA_CUTS: tuple[tuple[int, int, str], ...] = (
    (0, 72, "stillness_first_step"),
    (72, 144, "drag_macro"),
    (144, 216, "corridor_hero"),
    (216, 288, "exhale_fade"),
)

DEFAULT_OUT_DIR = Path("out")


def resolve_adapter_exe(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_val = os.environ.get("CYBR_GRASS_ADAPTER")
    if env_val:
        candidates.append(Path(env_val))
    cg_file = Path(cybr_grass.__file__).resolve()
    if len(cg_file.parents) >= 3:
        candidates.append(cg_file.parents[2] / "integrations" / "cybrvybe" / "film-grass.exe")
    candidates.append(Path.cwd().parent / "cybr-grass" / "integrations" / "cybrvybe" / "film-grass.exe")
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def smooth01(x: float) -> float:
    c = max(0.0, min(1.0, x))
    return c * c * (3.0 - 2.0 * c)


def _merge_meshes(meshes: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    pos_l, nrm_l, tan_l, col_l, idx_l = [], [], [], [], []
    off = 0
    for m in meshes:
        pos_l.append(m["positions_mm"])
        nrm_l.append(m["normals"])
        tan_l.append(m["tangents"])
        col_l.append(m["colors"])
        idx_l.append(m["indices"] + np.uint32(off))
        off += len(m["positions_mm"])
    return {
        "positions_mm": np.concatenate(pos_l, axis=0),
        "normals": np.concatenate(nrm_l, axis=0),
        "tangents": np.concatenate(tan_l, axis=0),
        "colors": np.concatenate(col_l, axis=0),
        "indices": np.concatenate(idx_l, axis=0),
    }


def _make_box_mm(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict[str, np.ndarray]:
    faces = [
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0, 0, 1), (1, 0, 0)),
        ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], (0, 0, -1), (-1, 0, 0)),
        ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], (1, 0, 0), (0, 0, -1)),
        ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1, 0, 0), (0, 0, 1)),
        ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], (0, 1, 0), (1, 0, 0)),
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0, -1, 0), (1, 0, 0)),
    ]
    vl, nl, tl, il = [], [], [], []
    for verts, n, t in faces:
        base = len(vl)
        for v in verts:
            vl.append(v); nl.append(n); tl.append(t)
        il.extend([base, base + 1, base + 2, base, base + 2, base + 3])
    pos = np.asarray(vl, dtype=np.float32)
    return {
        "positions_mm": pos,
        "normals": np.asarray(nl, dtype=np.float32),
        "tangents": np.asarray(tl, dtype=np.float32),
        "colors": np.ones_like(pos),
        "indices": np.asarray(il, dtype=np.uint32),
    }


def _make_box_m(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> dict[str, np.ndarray]:
    return _make_box_mm(x0 / SCALE, x1 / SCALE, y0 / SCALE, y1 / SCALE, z0 / SCALE, z1 / SCALE)


def _build_gallery_floor_and_walls() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Seamless wall-to-wall obsidian velvet floor (mat 2) + concrete gallery w/ doorways & moonlight window (mat 6)."""
    nx, nz = 24, 24
    xs = np.linspace(-6.0 / SCALE, 6.0 / SCALE, nx + 1, dtype=np.float32)
    zs = np.linspace(-6.5 / SCALE, 5.5 / SCALE, nz + 1, dtype=np.float32)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    pos = np.stack([gx, np.zeros_like(gx), gz], axis=-1).reshape(-1, 3)
    tris = []
    stride = nx + 1
    for j in range(nz):
        for i in range(nx):
            a = j * stride + i
            tris.extend([a, a + stride, a + 1, a + 1, a + stride, a + stride + 1])
    floor = {
        "positions_mm": pos,
        "normals": np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "tangents": np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float32), pos.shape).copy(),
        "colors": np.ones_like(pos),
        "indices": np.asarray(tris, dtype=np.uint32),
    }

    walls = [
        # Left concrete gallery wall.
        _make_box_m(-5.80, -0.70, 0.0, 4.20, -4.35, -4.05),
        # Pitch-dark recessed left-center doorway alcove.
        _make_box_m(-0.85, 0.35, 0.0, 4.20, -6.40, -6.10),
        _make_box_m(-0.95, -0.70, 0.0, 4.20, -6.40, -4.05),
        _make_box_m(0.25, 0.50, 0.0, 4.20, -6.40, -4.05),
        # Center concrete doorway pier.
        _make_box_m(0.25, 0.88, 0.0, 4.20, -4.35, -4.05),
        # Right-center recessed concrete gallery bay.
        _make_box_m(0.88, 2.35, 0.0, 4.20, -4.85, -4.55),
        # Right dark return concrete pier.
        _make_box_m(2.25, 2.60, 0.0, 4.20, -4.55, -3.80),
        # Left enclosure wall.
        _make_box_m(-5.80, -5.50, 0.0, 4.20, -6.50, 5.50),
        # Ceiling slab flush with right wall outer face (x <= 2.38, NO exterior overhang blocking clerestory!).
        # Split to leave a wide back-wall skylight cove slot (x in [-5.40, 1.85], z in [-4.05, -2.65]).
        _make_box_m(-5.80, 2.38, 4.00, 4.35, -6.50, -4.05),
        _make_box_m(-5.80, 2.38, 4.00, 4.35, -2.65, 5.50),
        _make_box_m(-5.80, -5.40, 4.00, 4.35, -4.05, -2.65),
        _make_box_m(1.85, 2.38, 4.00, 4.35, -4.05, -2.65),
        # Exterior sun-blocking louver wall shielding skylight cove from direct MOON_DIR rays.
        _make_box_m(1.95, 2.20, 4.00, 10.50, -4.30, -2.45),
        # Right gallery wall (x = 2.25..2.38) with low clerestory moonlight window cutout (y = 0.72..1.56, z = -3.35..1.10).
        _make_box_m(2.25, 2.38, 0.0, 0.72, -6.50, 5.50),       # lower sill
        _make_box_m(2.25, 2.38, 1.56, 4.20, -6.50, 5.50),      # upper lintel
        _make_box_m(2.25, 2.38, 0.72, 1.56, -6.50, -3.35),     # north jamb
        _make_box_m(2.25, 2.38, 0.72, 1.56, 1.10, 5.50),       # south jamb
        # Slender vertical window mullion casting iconic shadow bar at far end of moonlight beam.
        _make_box_m(2.20, 2.38, 0.72, 1.56, -2.72, -2.54),
        # Exterior shroud blocking legacy compiled film-grass.exe Spot 2 (+2.60,2.55,+1.85); Spot 1 shines through window.
        _make_box_m(2.38, 3.35, 1.85, 3.25, 1.15, 2.55),
    ]
    return floor, _merge_meshes(walls)


def generate_moonlight_hdri(path: Path, width: int = 2048, height: int = 1024) -> Path:
    """Azimuthally symmetric cool museum night dome so envRotDeg carries per-frame sim_t with zero sky drift."""
    path.parent.mkdir(parents=True, exist_ok=True)
    el = 90.0 - (np.arange(height, dtype=np.float32)[:, None] + 0.5) * 180.0 / height
    sin_e = np.sin(np.radians(el))
    up = np.clip(sin_e, 0.0, 1.0)
    down = np.clip(-sin_e, 0.0, 1.0)

    horizon = np.array([0.160, 0.200, 0.265], dtype=np.float32)
    mid_sky = np.array([0.400, 0.490, 0.630], dtype=np.float32)
    zenith = np.array([0.850, 1.040, 1.320], dtype=np.float32)
    lower = np.array([0.026, 0.032, 0.044], dtype=np.float32)

    t_lo = np.clip(up / 0.45, 0.0, 1.0)
    t_hi = np.clip((up - 0.45) / 0.55, 0.0, 1.0)
    sky_up = horizon[None, None, :] * (1.0 - t_lo[..., None]) + mid_sky[None, None, :] * t_lo[..., None]
    sky_up = sky_up * (1.0 - (t_hi ** 1.4)[..., None]) + zenith[None, None, :] * (t_hi ** 1.4)[..., None]
    t_dn = np.clip(down / 0.25, 0.0, 1.0)
    prof = np.where(sin_e[..., None] >= 0.0, sky_up, horizon[None, None, :] * (1.0 - t_dn[..., None]) + lower[None, None, :] * t_dn[..., None])
    out = np.broadcast_to(prof, (height, width, 3)).astype(np.float32).copy()
    if not cv2.imwrite(str(path), out[:, :, ::-1]):
        raise RuntimeError(f"Failed to write HDRI: {path}")
    return path


def _build_velvet_fibers(seed: int = 9303) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w_m = 2.0 * CARPET_HALF_X_M
    l_m = CARPET_Z1_M - CARPET_Z0_M
    aspect = l_m / w_m
    nx = int(math.sqrt(N_FIBERS / aspect))
    nz = N_FIBERS // nx
    xs = np.linspace(-CARPET_HALF_X_M, CARPET_HALF_X_M, nx, endpoint=False) + (0.5 * w_m / nx)
    zs = np.linspace(CARPET_Z0_M, CARPET_Z1_M, nz, endpoint=False) + (0.5 * l_m / nz)
    gx, gz = np.meshgrid(xs, zs, indexing="xy")
    xf = gx.reshape(-1)
    zf = gz.reshape(-1)
    if len(xf) < N_FIBERS:
        rem = N_FIBERS - len(xf)
        xf = np.concatenate([xf, rng.uniform(-CARPET_HALF_X_M, CARPET_HALF_X_M, rem)])
        zf = np.concatenate([zf, rng.uniform(CARPET_Z0_M, CARPET_Z1_M, rem)])
    xf = xf[:N_FIBERS] + rng.uniform(-0.42 * w_m / nx, 0.42 * w_m / nx, N_FIBERS)
    zf = zf[:N_FIBERS] + rng.uniform(-0.42 * l_m / nz, 0.42 * l_m / nz, N_FIBERS)

    roots = np.stack([xf / SCALE, np.zeros(N_FIBERS, dtype=np.float64), zf / SCALE], axis=1)
    tx = np.clip((CARPET_HALF_X_M - np.abs(xf)) / 0.36, 0.0, 1.0)
    tz = np.clip(np.minimum(zf - CARPET_Z0_M, CARPET_Z1_M - zf) / 0.45, 0.0, 1.0)
    tx = tx * tx * (3.0 - 2.0 * tx)
    tz = tz * tz * (3.0 - 2.0 * tz)
    edge_taper = tx * tz
    heights_m = np.maximum(0.00025, rng.uniform(0.0007, 0.0014, N_FIBERS) * edge_taper)  # 0.25..1.4 mm velvety nap
    seg_lens = np.broadcast_to(((heights_m / SCALE) / 11.0)[:, None], (N_FIBERS, 11)).copy()
    w_mm = rng.uniform(0.055, 0.080, N_FIBERS)           # 0.88..1.28 mm full diameter
    seeds = rng.random(N_FIBERS)

    up_dir = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float64), (N_FIBERS, 3)).copy()
    tilt_x = rng.normal(0.0, 0.36, N_FIBERS)
    tilt_z = rng.normal(0.0, 0.36, N_FIBERS)
    base_dir = unit(up_dir + np.stack([tilt_x, np.zeros(N_FIBERS), tilt_z], axis=1))

    rest_paths = np.empty((N_FIBERS, 12, 3), dtype=np.float64)
    rest_paths[:, 0, :] = roots
    rest_paths[:, 1:, :] = roots[:, None, :] + np.cumsum(base_dir[:, None, :] * seg_lens[:, :, None], axis=1)

    az = rng.uniform(0.0, 2.0 * math.pi, N_FIBERS).astype(np.float32)
    offsets = np.arange(N_FIBERS, dtype=np.float32) * 12.0
    organs = np.zeros((N_FIBERS, 12), dtype=np.float32)
    organs[:, 0] = offsets
    organs[:, 1] = w_mm.astype(np.float32)
    organs[:, 2] = 11.0  # species = 11 (velvetPile)
    organs[:, 3] = 1.0   # pages = 1
    organs[:, 4:7] = 1.0
    organs[:, 7] = 0.5
    organs[:, 8] = az
    organs[:, 9] = -1001.0
    organs[:, 10] = 0.0
    organs[:, 11] = seeds.astype(np.float32)

    return {
        "xm": xf,
        "zm": zf,
        "roots": roots,
        "base_dir": base_dir,
        "seg_lens": seg_lens,
        "rest_paths": rest_paths.astype(np.float32),
        "organs": organs,
    }


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return a * (1.0 - h) + b * h + k * h * (1.0 - h)


def _footprint_mask(xm: np.ndarray, zm: np.ndarray, fx: float, fz: float, yaw: float, is_right: bool) -> np.ndarray:
    """Anatomical barefoot SDF depression mask in [0..1] — mirrored bit-for-bit in grass_microdetail.glsl."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx = xm - fx
    dz = zm - fz
    lx = dx * cy - dz * sy
    lz = -(dx * sy + dz * cy)
    sgn = 1.0 if is_right else -1.0
    sx = lx * sgn

    heel = np.exp(-(((sx - 0.003) / 0.039) ** 2 + ((lz + 0.102) / 0.052) ** 2) * 1.30)
    arch = 0.96 * np.exp(-(((sx - 0.012) / 0.036) ** 2 + ((lz + 0.018) / 0.074) ** 2) * 1.30)
    ball = np.exp(-(((sx + 0.002) / 0.057) ** 2 + ((lz - 0.058) / 0.052) ** 2) * 1.30)
    sole = _smax(_smax(heel, arch, 0.24), ball, 0.24)
    scoop = 0.26 * np.exp(-(((sx + 0.040) / 0.028) ** 2 + ((lz + 0.014) / 0.038) ** 2) * 1.65)
    m = np.maximum(0.0, sole - scoop)
    toes = (
        (-0.036, 0.132, 0.020, 0.024),
        (-0.010, 0.134, 0.013, 0.018),
        ( 0.012, 0.125, 0.012, 0.016),
        ( 0.031, 0.112, 0.011, 0.014),
        ( 0.047, 0.095, 0.010, 0.012),
    )
    for tx, tz, rx, rz in toes:
        toe = np.exp(-(((sx - tx) / rx) ** 2 + ((lz - tz) / rz) ** 2) * 1.65)
        m = np.maximum(m, toe)
    return np.clip((m - 0.16) / 0.56, 0.0, 1.0)


def _drag_arc_pos(u: float) -> tuple[float, float, float, float]:
    """Sweeping S-curved drag ribbon mirrored bit-for-bit in grass_microdetail.glsl."""
    uc = max(0.0001, min(1.0, u))
    z = 1.15 - 4.40 * uc
    p_u = uc ** 0.88
    x = 0.54 - 0.36 * math.sin(math.pi * p_u) + 0.08 * uc
    dx = -0.36 * math.pi * 0.88 * (uc ** -0.12) * math.cos(math.pi * p_u) + 0.08
    dz = -4.40
    inv = 1.0 / max(1e-6, math.hypot(dx, dz))
    return x, z, dx * inv, dz * inv


def _eval_velvet_frame(
    fib: dict,
    crush: np.ndarray,
    lay_x: np.ndarray,
    lay_z: np.ndarray,
    s_profile: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    c_cl = np.clip(crush, 0.0, 1.0)
    bend = (c_cl[:, None] * s_profile[None, :]) * 3.8
    lay_vec = np.stack([lay_x, np.zeros_like(lay_x), lay_z], axis=1)
    dirs = fib["base_dir"][:, None, :] + bend[:, :, None] * lay_vec[:, None, :]
    d_unit = dirs / np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    min_y = 0.05
    fix = d_unit[:, :, 1] < min_y
    if np.any(fix):
        horiz = np.stack([d_unit[:, :, 0], np.zeros_like(d_unit[:, :, 1]), d_unit[:, :, 2]], axis=2)
        h_n = np.maximum(1.0e-12, np.linalg.norm(horiz, axis=2, keepdims=True))
        lifted = horiz / h_n * math.sqrt(1.0 - min_y * min_y) + np.array([0.0, min_y, 0.0])
        d_unit = np.where(fix[:, :, None], lifted, d_unit)

    roots = fib["roots"]
    seg_lens = fib["seg_lens"]
    pos = np.empty((N_FIBERS, 12, 3), dtype=np.float64)
    pos[:, 0, :] = roots
    pos[:, 1:, :] = roots[:, None, :] + np.cumsum(d_unit * seg_lens[:, :, None], axis=1)

    dl = np.linalg.norm(np.diff(pos, axis=1), axis=2)
    max_arc_err = float(np.max(np.abs(dl - seg_lens) / seg_lens))
    max_floor_pen = float(max(0.0, -np.min(pos[:, :, 1])))

    xyzt = np.empty((N_FIBERS, 12, 4), dtype=np.float32)
    xyzt[:, :, :3] = pos.astype(np.float32)
    xyzt[:, :, 3] = np.broadcast_to(c_cl[:, None], (N_FIBERS, 12)).astype(np.float32)
    return xyzt, max_arc_err, max_floor_pen


def _write_velvet_chunk(f, material: int, rest_paths: np.ndarray, organs: np.ndarray, scale: float, origin_arr: np.ndarray) -> None:
    rows, cols = 9, 8
    tri = ring_indices(rows, cols, verify=True)
    n_v = 72
    idx = (tri[None, :] + np.arange(len(organs), dtype=np.uint32)[:, None] * n_v).reshape(-1)
    ids = organs[:, 0].astype(np.int32) // 12
    p_sel = rest_paths[ids]
    t_rows = np.linspace(0.0, 11.0, rows, dtype=np.float32)
    k0 = np.clip(np.floor(t_rows).astype(np.int32), 0, 10)
    frac = (t_rows - k0)[None, :, None, None]
    spine = p_sel[:, k0, None, :] * (1.0 - frac) + p_sel[:, k0 + 1, None, :] * frac
    axis0 = unit(p_sel[:, 1] - p_sel[:, 0]).astype(np.float32)
    az = organs[:, 8].astype(np.float32)
    ref_v = np.stack([np.cos(az), np.zeros_like(az), np.sin(az)], axis=1)
    side0 = unit(np.cross(ref_v, axis0)).astype(np.float32)
    face0 = unit(np.cross(side0, axis0)).astype(np.float32)
    angles = (np.arange(cols, dtype=np.float32) * (2.0 * math.pi / cols))[None, None, :, None]
    w_col = organs[:, 1, None, None, None].astype(np.float32)
    pts = (spine + (np.cos(angles) * side0[:, None, None, :] + np.sin(angles) * face0[:, None, None, :]) * w_col).reshape(len(organs), n_v, 3)

    v = np.zeros((len(organs), n_v, 16), dtype=np.float32)
    v[:, :, :3] = pts * np.float32(scale) + origin_arr
    v[:, :, 5] = 1.0
    v[:, :, 8] = 1.0
    v[:, :, 11:] = 1.0
    f.write(_CHUNK_HEADER.pack(int(material), v.size // 16, idx.size))
    v.astype("<f4").tofile(f)
    idx.astype("<u4").tofile(f)
    fields = organs.copy()
    fields[:, 3] = 100.0
    fields.astype("<f4").tofile(f)


def export_velvet_preview_ply(out_path: str | Path, max_fibers: int = 8000, seed: int = 9303) -> Path:
    floor, walls = _build_gallery_floor_and_walls()
    parts_pos = [floor["positions_mm"], walls["positions_mm"]]
    parts_nrm = [floor["normals"], walls["normals"]]
    parts_col = [np.full_like(floor["positions_mm"], [0.02, 0.025, 0.03]), np.full_like(walls["positions_mm"], [0.28, 0.30, 0.33])]
    off = 0
    parts_idx = []
    for m in (floor, walls):
        parts_idx.append(m["indices"] + np.uint32(off))
        off += len(m["positions_mm"])

    if max_fibers > 0:
        fib = _build_velvet_fibers(seed=seed)
        crush = np.zeros(N_FIBERS, dtype=np.float64)
        for fx, fz, yaw, is_r, _tl in FOOTSTEPS[:6]:
            crush = np.maximum(crush, _footprint_mask(fib["xm"], fib["zm"], fx, fz, yaw, is_r))
        n_sel = min(max_fibers, N_FIBERS)
        step = max(1, N_FIBERS // n_sel)
        ids = np.arange(0, N_FIBERS, step, dtype=np.int32)[:n_sel]
        roots = fib["roots"][ids]
        tips = fib["rest_paths"][ids, 11, :]
        p0 = roots + np.array([-0.15, 0.0, 0.0])
        p1 = roots + np.array([0.15, 0.0, 0.0])
        p2 = tips + np.stack([np.zeros(n_sel), np.zeros(n_sel), -crush[ids] * 1.4], axis=1)
        f_pos = np.stack([p0, p1, p2], axis=1).reshape(-1, 3).astype(np.float32)
        f_nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), f_pos.shape).copy()
        c_v = np.clip(crush[ids], 0.0, 1.0)[:, None]
        fc = c_v * np.array([0.12, 0.15, 0.20], dtype=np.float32) + (1.0 - c_v) * np.array([0.015, 0.018, 0.025], dtype=np.float32)
        f_col = np.repeat(fc[:, None, :], 3, axis=1).reshape(-1, 3)
        f_idx = (np.array([0, 1, 2], dtype=np.uint32)[None, :] + np.arange(n_sel, dtype=np.uint32)[:, None] * 3 + np.uint32(off)).reshape(-1)
        parts_pos.append(f_pos); parts_nrm.append(f_nrm); parts_col.append(f_col); parts_idx.append(f_idx)

    return export_ply(
        out_path,
        np.concatenate(parts_pos, axis=0),
        colors=np.concatenate(parts_col, axis=0),
        normals=np.concatenate(parts_nrm, axis=0),
        indices=np.concatenate(parts_idx, axis=0),
        scale=SCALE,
        colors_linear=True,
    )


def bake_velvet_assets(
    force: bool = False,
    lookdev: bool = False,
    rebuild_ode: bool = False,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path, Path, Path, dict]:
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "velvet.bin"
    nodes_path = cache_dir / ("velvet_lookdev.nodes" if lookdev else "velvet.nodes")
    hdri_path = cache_dir / "gallery_moon_2k.hdr"
    tel_path = cache_dir / "velvet_telemetry.npz"
    meta_path = cache_dir / ("velvet_meta_lookdev.json" if lookdev else "velvet_meta.json")

    n_out = 1 if lookdev else TOTAL_FRAMES
    expected_nodes_bytes = n_out * _CYBRVYBE_TOTAL_SLOTS * 16
    existing_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    stage_ok = not force and existing_meta.get("stage_version") == STAGE_VERSION and bin_path.is_file() and hdri_path.is_file()
    ode_ok = not rebuild_ode and nodes_path.is_file() and nodes_path.stat().st_size == expected_nodes_bytes and (lookdev or tel_path.is_file())
    if stage_ok and ode_ok:
        print(f"[cache] Reusing velvet stage & lodging cache in {cache_dir}", flush=True)
        return bin_path, nodes_path, hdri_path, tel_path, existing_meta

    t0 = time.perf_counter()
    generate_moonlight_hdri(hdri_path)
    floor, walls = _build_gallery_floor_and_walls()
    fib = _build_velvet_fibers(seed=9303)
    if N_FIBERS * 12 > CYBRVYBE_META_BASE:
        raise RuntimeError(f"Fiber vertices exceed CYBRVYBE_META_BASE ({CYBRVYBE_META_BASE})!")

    with bin_path.open("wb") as f:
        _write_chunk(f, 2, floor["positions_mm"], floor["normals"], floor["tangents"], floor["colors"], floor["indices"], SCALE, ORIGIN)
        _write_chunk(f, 6, walls["positions_mm"], walls["normals"], walls["tangents"], walls["colors"], walls["indices"], SCALE, ORIGIN)
        _write_velvet_chunk(f, 3, fib["rest_paths"], fib["organs"], SCALE, ORIGIN)
    print(f"    Wrote {bin_path.name} ({bin_path.stat().st_size / (1024 * 1024):.1f} MiB) in {time.perf_counter() - t0:.2f}s", flush=True)

    t1 = time.perf_counter()
    xm, zm = fib["xm"], fib["zm"]
    fp_masks = [_footprint_mask(xm, zm, fx, fz, yaw, is_r) for fx, fz, yaw, is_r, _tl in FOOTSTEPS]
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.08

    crush = np.zeros(N_FIBERS, dtype=np.float64)
    lay_x = np.zeros(N_FIBERS, dtype=np.float64)
    lay_z = np.full(N_FIBERS, -1.0, dtype=np.float64)

    def advance_to(t_prev: float, t_cur: float, n_sub: int = 3) -> None:
        nonlocal crush, lay_x, lay_z
        dt = (t_cur - t_prev) / float(n_sub)
        if dt <= 0.0:
            return
        decay = math.exp(-dt / RECOVERY_TAU_S)
        for si in range(n_sub):
            ts = t_prev + (si + 1) * dt
            crush *= decay
            for (fx, fz, yaw, _is_r, t_land), fmask in zip(FOOTSTEPS, fp_masks):
                if t_land - 0.12 <= ts <= t_land + 0.55:
                    w_press = smooth01((ts - (t_land - 0.12)) / 0.18)
                    upd = (fmask * w_press) > crush
                    crush = np.maximum(crush, fmask * w_press)
                    if np.any(upd):
                        lay_x = np.where(upd, -math.sin(yaw), lay_x)
                        lay_z = np.where(upd, -math.cos(yaw), lay_z)
            if 1.4 <= ts <= 8.4:
                u_d = (ts - 1.4) / 7.0
                dx, dz, tx, tz = _drag_arc_pos(u_d)
                d_mask = np.clip(np.exp(-(((xm - dx) / 0.068) ** 2 + ((zm - dz) / 0.088) ** 2) * 1.4), 0.0, 1.0)
                strong = d_mask > 0.16
                if np.any(strong):
                    lay_x = np.where(d_mask >= crush * 0.85, tx, lay_x)
                    lay_z = np.where(d_mask >= crush * 0.85, tz, lay_z)
                crush = np.maximum(crush, d_mask * 1.0)

    if lookdev:
        advance_to(0.0, 8.4, n_sub=252)
    worst_arc, worst_floor = 0.0, 0.0
    mean_crush = np.zeros(n_out, dtype=np.float64)
    prev_t = 0.0
    with nodes_path.open("wb") as nf:
        for fi in range(n_out):
            ts = 8.4 if lookdev else (fi / float(FPS))
            if not lookdev and fi > 0:
                advance_to(prev_t, ts, n_sub=3)
            prev_t = ts
            xyzt, arc_err, floor_pen = _eval_velvet_frame(fib, crush, lay_x, lay_z, s_profile)
            worst_arc = max(worst_arc, arc_err)
            worst_floor = max(worst_floor, floor_pen)
            mean_crush[fi] = float(np.mean(crush))
            pack_cybrvybe_nodes(xyzt).tofile(nf)
            if n_out > 1 and (fi == 0 or (fi + 1) % 96 == 0 or fi == n_out - 1):
                print(f"    [bake f={fi:3d}/{n_out}] mean_crush={mean_crush[fi]:.4f} arc_err={worst_arc:.2e} floor_pen={worst_floor:.3f}mm", flush=True)

    print(f"    Baked {n_out} velvet lodging frame(s) in {time.perf_counter() - t1:.2f}s | arc_err={worst_arc:.2e}, floor_pen={worst_floor:.3f}mm", flush=True)
    if worst_arc > 1e-6 or worst_floor > 0.01:
        raise RuntimeError(f"Physics invariant violated: arc={worst_arc}, floor={worst_floor}")

    if not lookdev:
        np.savez(tel_path, sim_t=np.arange(TOTAL_FRAMES, dtype=np.float64) / float(FPS), mean_crush=mean_crush)

    meta = {
        "stage_version": STAGE_VERSION,
        "total_frames": n_out,
        "fps": FPS,
        "n_fibers": N_FIBERS,
        "max_arc_err": worst_arc,
        "worst_floor_pen_mm": worst_floor,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bin_path, nodes_path, hdri_path, tel_path, meta


def _camera_for_shot(shot: str, u: float, t_sec: float) -> tuple[tuple[float, float, float], tuple[float, float, float], float, float, float, float, float]:
    s = smooth01(u)
    dx = 0.002 * math.sin(0.65 * t_sec)
    if shot == "stillness_first_step":
        pos = (ORIGIN_X - 0.12 + 0.05 * s + dx, 0.36 + 0.04 * s, 1.38 - 0.18 * s)
        tgt = (ORIGIN_X + 0.02, 0.02, -0.15 - 0.12 * s)
        return pos, tgt, 38.0, 2.4, 1.18, 2500.0, 2.98
    if shot == "drag_macro":
        pos = (ORIGIN_X + 0.02 + 0.06 * s + dx, 0.28 + 0.04 * s, 0.78 - 0.36 * s)
        tgt = (ORIGIN_X + 0.18, 0.02, -0.85 - 0.28 * s)
        return pos, tgt, 42.0, 2.2, 0.98, 2500.0, 2.98
    if shot == "corridor_hero":
        pos = (ORIGIN_X - 0.06 + 0.04 * s + dx, 0.36 + 0.03 * s, 1.66 - 0.12 * s)
        tgt = (ORIGIN_X - 0.04, -0.32, -2.10)
        return pos, tgt, 35.0, 2.2, 1.36, 2500.0, 2.98
    # exhale_fade
    pos = (ORIGIN_X - 0.14 - 0.06 * s + dx, 0.44 + 0.08 * s, 1.69 + 0.12 * s)
    tgt = (ORIGIN_X - 0.04, -0.22, -2.05)
    return pos, tgt, 35.0, 2.6, 1.64, 2500.0, 2.92


def _format_track_line(label: str, cam, frame_idx: int, sim_t: float) -> str:
    pos, tgt, focal, fstop, focus, env_int, ev = cam
    mx, my, mz = MOON_DIR
    return (
        f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
        f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} {ev:.3f} "
        f"{mx:.4f} {my:.4f} {mz:.4f} 18000.0 0.720 0.855 1.000 {env_int:.1f} {sim_t:.4f}"
    )


def synthesize_velvet_audio(duration_s: float, out_wav: Path) -> dict:
    """Minimalist A24 thriller audio: soft plush velvet footsteps + whisper drag + gallery air."""
    from scipy.io import wavfile
    from scipy.signal import butter, filtfilt

    n = int(round(duration_s * AUDIO_RATE))
    t = np.arange(n, dtype=np.float64) / float(AUDIO_RATE)
    rng = np.random.default_rng(7703)

    b_r, a_r = butter(2, [140.0 / (AUDIO_RATE * 0.5), 480.0 / (AUDIO_RATE * 0.5)], btype="band")
    air_l = filtfilt(b_r, a_r, rng.standard_normal(n))
    air_r = filtfilt(b_r, a_r, rng.standard_normal(n))
    room = np.stack([air_l, air_r], axis=1) * 0.08
    drone = 0.032 * (np.sin(2.0 * math.pi * 185.0 * t) + 0.5 * np.sin(2.0 * math.pi * 277.18 * t))
    drone *= 0.55 + 0.45 * np.sin(2.0 * math.pi * t / duration_s - 0.5)
    room += np.stack([drone, drone * 0.94], axis=1)

    steps = np.zeros((n, 2), dtype=np.float64)
    b_f, a_f = butter(2, [110.0 / (AUDIO_RATE * 0.5), 950.0 / (AUDIO_RATE * 0.5)], btype="band")
    for fx, _fz, _yaw, is_r, t_land in FOOTSTEPS:
        i0 = int(round(t_land * AUDIO_RATE))
        ln = min(n - i0, int(round(0.28 * AUDIO_RATE)))
        if ln <= 16:
            continue
        dt = np.arange(ln, dtype=np.float64) / float(AUDIO_RATE)
        thump = np.sin(2.0 * math.pi * (86.0 - 24.0 * dt / 0.28) * dt) * np.exp(-dt * 24.0)
        brush = filtfilt(b_f, a_f, rng.standard_normal(ln)) * np.exp(-dt * 18.0) * 0.55
        sig = (thump * 0.55 + brush) * 0.34
        pan = max(-0.6, min(0.6, fx * 1.4 + (0.08 if is_r else -0.08)))
        th = (pan + 1.0) * (math.pi * 0.25)
        steps[i0 : i0 + ln, 0] += sig * math.cos(th)
        steps[i0 : i0 + ln, 1] += sig * math.sin(th)

    drag = np.zeros((n, 2), dtype=np.float64)
    i_d0, i_d1 = int(round(1.4 * AUDIO_RATE)), int(round(8.4 * AUDIO_RATE))
    nd = i_d1 - i_d0
    b_d, a_d = butter(2, [900.0 / (AUDIO_RATE * 0.5), 4200.0 / (AUDIO_RATE * 0.5)], btype="band")
    env_d = np.sin(np.linspace(0.0, math.pi, nd)) ** 0.7
    drag[i_d0:i_d1, 0] = filtfilt(b_d, a_d, rng.standard_normal(nd)) * env_d * 0.085
    drag[i_d0:i_d1, 1] = filtfilt(b_d, a_d, rng.standard_normal(nd)) * env_d * 0.075

    wet = apply_gallery_reverb(steps + drag)
    mix = master_audio(room + steps * 0.75 + drag * 0.55 + wet * 0.55)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_wav), AUDIO_RATE, np.clip(np.rint(mix * 32767.0), -32768, 32767).astype(np.int16))
    rms_db = float(20.0 * np.log10(max(1e-9, np.sqrt(np.mean(mix ** 2)))))
    peak_db = float(20.0 * np.log10(max(1e-9, np.max(np.abs(mix)))))
    return {"mode": "velvet_procedural", "rms_dbfs": round(rms_db, 2), "peak_dbfs": round(peak_db, 2)}


def _run_renderer(adapter_exe: Path, track: Path, rgba: Path, bin_p: Path, nodes_p: Path, hdri_p: Path, w: int, h: int, upscaler: str, scale: float, bounces: int) -> list[float]:
    cmd = [
        str(adapter_exe), str(track.resolve()), str(w), str(h), "1", str(rgba.resolve()), str(bin_p.resolve()), "0", str(nodes_p.resolve()), str(hdri_p.resolve()),
        "--upscaler", upscaler, "--scale", f"{scale:.2f}", "--style", "velvet", "--bounces", str(bounces), "--direct-frame", "--no-tiling",
    ]
    print(f"[render] {track.name} ({w}x{h} scale={scale:.2f} b={bounces})", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=adapter_exe.parent)
    ms_list: list[float] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip()
        if line.startswith(("LOADED", "DLSS_CAPS", "ERROR")):
            print("    " + line, flush=True)
        elif line.startswith("FRAME "):
            for tok in line.split():
                if tok.startswith("ms="):
                    ms_list.append(float(tok[3:]))
            if len(ms_list) <= 2 or len(ms_list) % 60 == 0:
                print("    " + line, flush=True)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"film-grass.exe exited with code {rc}")
    return ms_list


def _make_contact_sheet(images: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 2) -> None:
    h, w = images[0][1].shape[:2]
    tw, th = 640, int(round(640 * h / w))
    rows = math.ceil(len(images) / cols)
    sheet = np.full((rows * th, cols * tw, 3), 6, dtype=np.uint8)
    for i, (label, bgr) in enumerate(images):
        r, c = divmod(i, cols)
        tile = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, th - 30), (tw, th), (6, 8, 12), -1)
        cv2.putText(tile, label, (12, th - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 244), 1, cv2.LINE_AA)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Invisible Presence obsidian velvet film powered by cybr-grass.")
    ap.add_argument("--mode", choices=("lookdev", "master"), default="lookdev")
    ap.add_argument("--upscaler", choices=("rr", "sr", "tsr"), default="rr")
    ap.add_argument("--scale", type=float, default=0.67)
    ap.add_argument("--bounces", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--export-ply", type=Path, default=None)
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--rebuild-ode", action="store_true")
    ap.add_argument("--bake-only", action="store_true")
    ap.add_argument("--cleanup-rgba", action="store_true")
    args = ap.parse_args(argv)

    if args.export_ply is not None:
        p = export_velvet_preview_ply(args.export_ply)
        print(f"Exported standalone velvet PLY: {p} ({p.stat().st_size / (1024 * 1024):.2f} MiB)", flush=True)
        return 0

    adapter_exe = None
    if not args.bake_only:
        adapter_exe = resolve_adapter_exe(args.adapter)
        if adapter_exe is None:
            print("film-grass.exe not found. Pass --adapter or run with --export-ply / --bake-only.", file=sys.stderr)
            return 1

    out_dir = args.out_dir
    cache_dir = out_dir / "cache"
    bin_p, nodes_p, hdri_p, _tel_p, _meta = bake_velvet_assets(
        force=args.rebuild, lookdev=(args.mode == "lookdev"), rebuild_ode=args.rebuild_ode, out_dir=out_dir
    )
    if args.bake_only:
        return 0

    assert adapter_exe is not None
    w, h = 1920, 1080
    if args.mode == "lookdev":
        track_p = cache_dir / "track_lookdev.txt"
        rgba_p = cache_dir / "frames_lookdev.rgba"
        lines, keep, labels = [], [], []
        for s_name in LOOKDEV_SHOTS:
            cam = _camera_for_shot(s_name, 0.5, 8.4)
            for _ in range(PREROLL_FRAMES):
                lines.append(_format_track_line(f"PREROLL_{s_name}", cam, 0, 8.4))
                keep.append(False); labels.append(s_name)
            lines.append(_format_track_line(s_name, cam, 0, 8.4))
            keep.append(True); labels.append(s_name)
        track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        ms = _run_renderer(adapter_exe, track_p, rgba_p, bin_p, nodes_p, hdri_p, w, h, args.upscaler, args.scale, args.bounces)
        print(f"    Lookdev GPU avg {np.mean(ms):.2f} ms ({1000.0 / np.mean(ms):.2f} fps), p95 {np.percentile(ms, 95):.2f} ms", flush=True)
        raw = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), h, w, 4))
        sub = out_dir / "lookdev"
        sub.mkdir(parents=True, exist_ok=True)
        tiles = []
        for idx, (kp, lbl) in enumerate(zip(keep, labels)):
            if not kp:
                continue
            bgr = cv2.cvtColor(np.array(raw[idx, :, :, :3], copy=True), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(sub / f"{lbl}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
            tiles.append((lbl, bgr))
        _make_contact_sheet(tiles, sub / "lookdev_sheet.jpg", cols=2)
        del raw
        if rgba_p.is_file():
            rgba_p.unlink()
        print(f"Saved lookdev sheet -> {sub / 'lookdev_sheet.jpg'}", flush=True)
        return 0

    track_p = cache_dir / "track_cinema.txt"
    rgba_p = cache_dir / "frames_cinema.rgba"
    lines: list[str] = []
    frame_to_slot: list[int] = [-1] * TOTAL_FRAMES
    slot = 0
    for cut_i, (f0, f1, shot) in enumerate(CINEMA_CUTS):
        c0 = _camera_for_shot(shot, 0.0, f0 / FPS)
        for _ in range(PREROLL_FRAMES):
            lines.append(_format_track_line(f"PREROLL_cut{cut_i}_{shot}", c0, f0, f0 / FPS))
            slot += 1
        for fi in range(f0, f1):
            u = (fi - f0) / max(1, f1 - f0 - 1)
            lines.append(_format_track_line(f"cut{cut_i}_{shot}", _camera_for_shot(shot, u, fi / FPS), fi, fi / FPS))
            frame_to_slot[fi] = slot
            slot += 1
    track_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t_ren = time.perf_counter()
    ms = _run_renderer(adapter_exe, track_p, rgba_p, bin_p, nodes_p, hdri_p, w, h, args.upscaler, args.scale, args.bounces)
    print(f"    Master GPU avg {np.mean(ms):.2f} ms ({1000.0 / np.mean(ms):.2f} fps), p95 {np.percentile(ms, 95):.2f} ms, wall {time.perf_counter() - t_ren:.1f}s", flush=True)

    wav_p = cache_dir / "velvet_audio.wav"
    a_stats = synthesize_velvet_audio(DURATION_S, wav_p)
    print(f"    Audio: {a_stats}", flush=True)

    mm = np.memmap(rgba_p, dtype=np.uint8, mode="r", shape=(len(lines), h, w, 4))
    sample_idx = (18, 54, 92, 126, 162, 198, 234, 270)
    tiles = []

    def gen():
        for fi in range(TOTAL_FRAMES):
            rgb = np.array(mm[frame_to_slot[fi], :, :, :3], copy=True)
            bgr = apply_cinema_halation(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), threshold=0.86, strength=0.14, streak_strength=0.03)
            if fi in sample_idx:
                shot_lbl = next(s for a, b, s in CINEMA_CUTS if a <= fi < b)
                tiles.append((f"f={fi:03d} | {shot_lbl} | {fi / FPS:.2f}s", bgr.copy()))
            yield bgr

    mp4_p = out_dir / "cybr_velvet_cinema.mp4"
    encode_muxed_video(gen(), wav_p, mp4_p, w, h, FPS, crf=15)
    sheet_p = out_dir / "cybr_velvet_cinema_sheet.jpg"
    _make_contact_sheet(tiles, sheet_p, cols=4)
    print(f"    MP4: {mp4_p} ({mp4_p.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    del mm
    if args.cleanup_rgba and rgba_p.is_file():
        rgba_p.unlink()
        print(f"    [cleanup] Removed {rgba_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
