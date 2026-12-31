"""Invisible Presence obsidian velvet micro-pile memory film.

Powered by ``cybr-grass``:
  - 44,000 tapered velvet micro-pile fibers densely packed in a moonlit gallery
  - 72 Hz viscoelastic lodging memory with 9 anatomical barefoot SDF prints + drag arc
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

STAGE_VERSION = 4
SCALE = 0.008
ORIGIN_X = 48.0
ORIGIN = np.array([ORIGIN_X, 0.0, 0.0], dtype=np.float32)

FPS = 24
DURATION_S = 12.0
TOTAL_FRAMES = int(round(FPS * DURATION_S))  # 288
PREROLL_FRAMES = 6

# Moonlit corridor carpet bounds (world meters).
CARPET_HALF_X_M = 0.95
CARPET_Z0_M = -1.85
CARPET_Z1_M = 1.55
N_FIBERS = 44000  # 44,000 * 12 = 528,000 <= CYBRVYBE_META_BASE (530,000)

RECOVERY_TAU_S = 14.0

# 9 anatomical barefoot strides (x_m, z_m, yaw_rad, is_right, t_land_s).
FOOTSTEPS: tuple[tuple[float, float, float, bool, float], ...] = (
    (-0.18,  1.28,  0.08, False, 0.65),
    ( 0.08,  0.90, -0.05, True,  1.45),
    (-0.20,  0.52,  0.09, False, 2.25),
    ( 0.04,  0.14, -0.06, True,  3.05),
    (-0.22, -0.24,  0.10, False, 3.85),
    ( 0.02, -0.62, -0.07, True,  4.65),
    (-0.24, -1.00,  0.08, False, 5.45),
    (-0.02, -1.36, -0.05, True,  6.25),
    (-0.26, -1.68,  0.06, False, 7.05),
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


def _build_gallery_floor_and_walls() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Matte obsidian velvet backing floor (mat 2) + concrete gallery w/ right clerestory slot (mat 6)."""
    nx, nz = 20, 20
    xs = np.linspace(-6.5 / SCALE, 6.5 / SCALE, nx + 1, dtype=np.float32)
    zs = np.linspace(-7.0 / SCALE, 7.0 / SCALE, nz + 1, dtype=np.float32)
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

    s = 1.0 / SCALE
    # Back wall, left wall, ceiling, and right wall leaving high clerestory slot (y = 2.65..3.60, z = -2.8..2.6)
    # projected directly onto floor x in [-0.52, +0.73] over footprints & curved drag arc.
    walls = [
        _make_box_mm(-4.8 * s, 4.8 * s, 0.0, 4.2 * s, -5.2 * s, -4.8 * s),     # back
        _make_box_mm(-5.0 * s, -4.6 * s, 0.0, 4.2 * s, -5.2 * s, 6.0 * s),    # left
        _make_box_mm(-5.0 * s, 4.8 * s, 3.9 * s, 4.3 * s, -5.2 * s, 6.0 * s), # ceiling
        _make_box_mm(4.2 * s, 4.6 * s, 0.0, 2.65 * s, -5.2 * s, 6.0 * s),     # right lower sill
        _make_box_mm(4.2 * s, 4.6 * s, 3.60 * s, 4.2 * s, -5.2 * s, 6.0 * s), # right upper lintel
        _make_box_mm(4.2 * s, 4.6 * s, 2.65 * s, 3.60 * s, -5.2 * s, -2.8 * s),
        _make_box_mm(4.2 * s, 4.6 * s, 2.65 * s, 3.60 * s, 2.6 * s, 6.0 * s),
    ]
    return floor, _merge_meshes(walls)


def generate_moonlight_hdri(path: Path, width: int = 2048, height: int = 1024) -> Path:
    """Eerie dark nocturnal studio dome with crisp cold silver-blue clerestory rim lobe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    az = np.radians((np.arange(width, dtype=np.float32) + 0.5) * 360.0 / width - 180.0)[None, :]
    el = 90.0 - (np.arange(height, dtype=np.float32)[:, None] + 0.5) * 180.0 / height
    out = np.full((height, width, 3), np.array([0.008, 0.011, 0.018], dtype=np.float32), dtype=np.float32)
    el_rad = np.radians(el)
    cos_a = np.sin(el_rad) * math.sin(math.radians(17.0)) + np.cos(el_rad) * math.cos(math.radians(17.0)) * np.cos(az - math.radians(104.0))
    moon = np.exp(-np.maximum(0.0, 1.0 - cos_a) * 65.0)[..., None] * np.array([8.5, 11.2, 16.0], dtype=np.float32)
    out = out + moon
    if not cv2.imwrite(str(path), out[:, :, ::-1].astype(np.float32)):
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
    # Top up remaining fibers with jittered samples inside the moonlit strip.
    if len(xf) < N_FIBERS:
        rem = N_FIBERS - len(xf)
        xf = np.concatenate([xf, rng.uniform(-CARPET_HALF_X_M, CARPET_HALF_X_M, rem)])
        zf = np.concatenate([zf, rng.uniform(CARPET_Z0_M, CARPET_Z1_M, rem)])
    xf = xf[:N_FIBERS] + rng.uniform(-0.42 * w_m / nx, 0.42 * w_m / nx, N_FIBERS)
    zf = zf[:N_FIBERS] + rng.uniform(-0.42 * l_m / nz, 0.42 * l_m / nz, N_FIBERS)

    roots = np.stack([xf / SCALE, np.zeros(N_FIBERS, dtype=np.float64), zf / SCALE], axis=1)
    heights_m = rng.uniform(0.018, 0.025, N_FIBERS)
    seg_lens = np.broadcast_to(((heights_m / SCALE) / 11.0)[:, None], (N_FIBERS, 11)).copy()
    w_mm = rng.uniform(0.50, 0.66, N_FIBERS)
    seeds = rng.random(N_FIBERS)

    # Slight organic upright nap jitter.
    up_dir = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float64), (N_FIBERS, 3)).copy()
    tilt_x = rng.normal(0.0, 0.06, N_FIBERS)
    tilt_z = rng.normal(0.0, 0.06, N_FIBERS)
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


def _footprint_mask(xm: np.ndarray, zm: np.ndarray, fx: float, fz: float, yaw: float, is_right: bool) -> np.ndarray:
    """Anatomical barefoot SDF depression mask in [0..1] (heel, arch, ball, 5 toes)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    dx = xm - fx
    dz = zm - fz
    # Local foot axes: lz points forward (-Z direction is forward travel), lx points right.
    lx = dx * cy - dz * sy
    lz = -(dx * sy + dz * cy)
    sgn = 1.0 if is_right else -1.0
    sx = lx * sgn  # positive = outer edge, negative = inner big-toe edge

    # Heel pad
    heel = np.exp(-(((sx) / 0.044) ** 2 + ((lz + 0.105) / 0.052) ** 2) * 1.25)
    # Narrowed outer lateral arch bridge
    arch = 0.78 * np.exp(-(((sx - 0.020) / 0.032) ** 2 + ((lz + 0.015) / 0.058) ** 2) * 1.35)
    # Wide forefoot / ball
    ball = np.exp(-(((sx + 0.004) / 0.062) ** 2 + ((lz - 0.062) / 0.052) ** 2) * 1.25)
    m = np.maximum(np.maximum(heel, arch), ball)
    # 5 anatomical toes (big toe inner negative sx -> pinky outer positive sx)
    toes = (
        (-0.040, 0.142, 0.022, 0.024),
        (-0.013, 0.143, 0.016, 0.019),
        ( 0.010, 0.135, 0.015, 0.018),
        ( 0.031, 0.123, 0.014, 0.016),
        ( 0.049, 0.106, 0.012, 0.014),
    )
    for tx, tz, rx, rz in toes:
        toe = np.exp(-(((sx - tx) / rx) ** 2 + ((lz - tz) / rz) ** 2) * 1.55)
        m = np.maximum(m, toe)
    return np.clip((m - 0.24) / 0.56, 0.0, 1.0)


def _drag_arc_pos(u: float) -> tuple[float, float, float, float]:
    """Smooth curved presence drag trail returning (x, z, tx, tz)."""
    z = 1.45 - 3.15 * u
    x = 0.38 - 0.30 * u + 0.12 * math.sin(u * math.pi * 1.35)
    dz = -3.15
    dx = -0.30 + 0.12 * math.pi * 1.35 * math.cos(u * math.pi * 1.35)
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
    # Brushed velvet lies nearly flat (~85 deg) along lay direction creating deep shadowed footprint impressions.
    bend = (c_cl[:, None] * s_profile[None, :]) * 3.8
    lay_vec = np.stack([lay_x, np.zeros_like(lay_x), lay_z], axis=1)
    dirs = fib["base_dir"][:, None, :] + bend[:, :, None] * lay_vec[:, None, :]
    d_unit = dirs / np.maximum(1.0e-12, np.linalg.norm(dirs, axis=2, keepdims=True))

    # Clamp minimum upward component so zero fibers penetrate y = 0.
    min_y = 0.08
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
    parts_col = [np.full_like(floor["positions_mm"], [0.02, 0.025, 0.03]), np.full_like(walls["positions_mm"], [0.09, 0.10, 0.12])]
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
        # Simple narrow vertical triangle per sampled fiber for fast standalone inspection.
        p0 = roots + np.array([-0.5, 0.0, 0.0])
        p1 = roots + np.array([0.5, 0.0, 0.0])
        p2 = tips + np.stack([np.zeros(n_sel), np.zeros(n_sel), -crush[ids] * 3.0], axis=1)
        f_pos = np.stack([p0, p1, p2], axis=1).reshape(-1, 3).astype(np.float32)
        f_nrm = np.broadcast_to(np.array([0.0, 1.0, 0.0], dtype=np.float32), f_pos.shape).copy()
        c_v = np.clip(crush[ids], 0.0, 1.0)[:, None]
        fc = c_v * np.array([0.36, 0.44, 0.56], dtype=np.float32) + (1.0 - c_v) * np.array([0.02, 0.025, 0.035], dtype=np.float32)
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
            # Active footsteps press velvet down cleanly and orient pile forward along stride.
            for (fx, fz, yaw, _is_r, t_land), fmask in zip(FOOTSTEPS, fp_masks):
                if t_land - 0.12 <= ts <= t_land + 0.55:
                    w_press = smooth01((ts - (t_land - 0.12)) / 0.18)
                    upd = (fmask * w_press) > crush
                    crush = np.maximum(crush, fmask * w_press)
                    if np.any(upd):
                        lay_x = np.where(upd, -math.sin(yaw), lay_x)
                        lay_z = np.where(upd, -math.cos(yaw), lay_z)
            # Sweeping curved drag arc brushes pile flat along tangent vector (1.4..8.4s).
            if 1.4 <= ts <= 8.4:
                u_d = (ts - 1.4) / 7.0
                dx, dz, tx, tz = _drag_arc_pos(u_d)
                d_mask = np.clip(np.exp(-(((xm - dx) / 0.052) ** 2 + ((zm - dz) / 0.072) ** 2) * 1.5), 0.0, 1.0)
                strong = d_mask > 0.16
                if np.any(strong):
                    lay_x = np.where(d_mask >= crush * 0.85, tx, lay_x)
                    lay_z = np.where(d_mask >= crush * 0.85, tz, lay_z)
                crush = np.maximum(crush, d_mask * 1.0)

    if lookdev:
        advance_to(0.0, 7.6, n_sub=228)
    worst_arc, worst_floor = 0.0, 0.0
    mean_crush = np.zeros(n_out, dtype=np.float64)
    prev_t = 0.0
    with nodes_path.open("wb") as nf:
        for fi in range(n_out):
            ts = 7.6 if lookdev else (fi / float(FPS))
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
    dx = 0.003 * math.sin(0.65 * t_sec)
    if shot == "stillness_first_step":
        pos = (ORIGIN_X - 0.16 + 0.08 * s + dx, 0.88 + 0.06 * s, 1.98 - 0.22 * s)
        tgt = (ORIGIN_X + 0.02, 0.01, 0.72 - 0.14 * s)
        return pos, tgt, 44.0, 2.4, math.dist(pos, tgt), 120.0, 0.26
    if shot == "drag_macro":
        pos = (ORIGIN_X - 0.08 + 0.10 * s + dx, 0.78 + 0.05 * s, 1.32 - 0.45 * s)
        tgt = (ORIGIN_X + 0.16, 0.01, 0.02 - 0.35 * s)
        return pos, tgt, 48.0, 2.2, math.dist(pos, tgt) * 0.94, 120.0, 0.28
    if shot == "corridor_hero":
        pos = (ORIGIN_X - 0.26 + 0.12 * s + dx, 1.02 + 0.06 * s, 2.25 - 0.24 * s)
        tgt = (ORIGIN_X + 0.06, 0.01, -0.18)
        return pos, tgt, 38.0, 2.6, math.dist(pos, tgt) * 0.78, 120.0, 0.28
    # exhale_fade
    pos = (ORIGIN_X - 0.22 - 0.10 * s + dx, 1.15 + 0.10 * s, 2.30 + 0.22 * s)
    tgt = (ORIGIN_X + 0.04, 0.01, -0.05)
    return pos, tgt, 40.0, 2.6, math.dist(pos, tgt) * 0.86, 120.0, 0.24


def _format_track_line(label: str, cam, frame_idx: int, sim_t: float) -> str:
    pos, tgt, focal, fstop, focus, env_int, ev = cam
    # Crisp cold silver-blue moonlight slicing diagonally through y=2.65..3.60 onto floor x in [-0.52, +0.73].
    return (
        f"{label} {pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f} "
        f"{tgt[0]:.5f} {tgt[1]:.5f} {tgt[2]:.5f} "
        f"{focal:.2f} {fstop:.2f} {focus:.4f} {frame_idx} {sim_t:.5f} {ev:.3f} "
        f"0.7600 0.5800 -0.2800 180000.0 0.660 0.820 1.000 {env_int:.1f} 0.00"
    )


def synthesize_velvet_audio(duration_s: float, out_wav: Path) -> dict:
    """Minimalist A24 thriller audio: soft plush velvet footsteps + whisper drag + gallery air."""
    from scipy.io import wavfile
    from scipy.signal import butter, filtfilt

    n = int(round(duration_s * AUDIO_RATE))
    t = np.arange(n, dtype=np.float64) / float(AUDIO_RATE)
    rng = np.random.default_rng(7703)

    # Eerie quiet room air resonance (clean low-mid, zero muddy sub-rumble).
    b_r, a_r = butter(2, [140.0 / (AUDIO_RATE * 0.5), 480.0 / (AUDIO_RATE * 0.5)], btype="band")
    air_l = filtfilt(b_r, a_r, rng.standard_normal(n))
    air_r = filtfilt(b_r, a_r, rng.standard_normal(n))
    room = np.stack([air_l, air_r], axis=1) * 0.08
    # Faint tense cold glass harmonic drone (F#3 + C#4).
    drone = 0.032 * (np.sin(2.0 * math.pi * 185.0 * t) + 0.5 * np.sin(2.0 * math.pi * 277.18 * t))
    drone *= 0.55 + 0.45 * np.sin(2.0 * math.pi * t / duration_s - 0.5)
    room += np.stack([drone, drone * 0.94], axis=1)

    # Soft muffled footsteps synced precisely to FOOTSTEPS landing times.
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

    # Whisper-soft silk/velvet drag sweep between 1.4..8.4s.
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
            cam = _camera_for_shot(s_name, 0.5, 7.6)
            for _ in range(PREROLL_FRAMES):
                lines.append(_format_track_line(f"PREROLL_{s_name}", cam, 0, 7.6))
                keep.append(False); labels.append(s_name)
            lines.append(_format_track_line(s_name, cam, 0, 7.6))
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
