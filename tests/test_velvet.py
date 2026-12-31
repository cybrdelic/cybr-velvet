"""Tests for cybr-velvet powered by cybr-grass."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import cybr_grass
import cybr_velvet
from cybr_velvet import cli


def test_public_imports() -> None:
    assert Path(cybr_grass.__file__).is_file()
    assert cybr_velvet.__version__ == "0.1.0"
    assert cli.N_FIBERS == 44000


def test_velvet_footprint_mask_bounds() -> None:
    xs = np.linspace(-0.3, 0.3, 80)
    zs = np.linspace(-0.3, 0.3, 80)
    gx, gz = np.meshgrid(xs, zs)
    m = cli._footprint_mask(gx.reshape(-1), gz.reshape(-1), 0.0, 0.0, 0.0, True)
    assert np.all(np.isfinite(m))
    assert float(np.min(m)) >= 0.0 and float(np.max(m)) <= 1.0
    assert float(np.sum(m > 0.5)) > 100


def test_velvet_lodging_invariants() -> None:
    fib = cli._build_velvet_fibers(seed=9303)
    crush = cli._footprint_mask(fib["xm"], fib["zm"], 0.0, 0.0, 0.0, False)
    lay_x = np.zeros(cli.N_FIBERS, dtype=np.float64)
    lay_z = np.full(cli.N_FIBERS, -1.0, dtype=np.float64)
    s_profile = (np.arange(1, 12, dtype=np.float64) / 11.0) ** 1.08
    xyzt, arc_err, floor_pen = cli._eval_velvet_frame(fib, crush, lay_x, lay_z, s_profile)
    assert xyzt.shape == (cli.N_FIBERS, 12, 4)
    assert np.all(np.isfinite(xyzt))
    assert arc_err < 1.0e-10
    assert floor_pen == 0.0


def test_all_shots_valid() -> None:
    for shot in cli.LOOKDEV_SHOTS:
        for u in (0.0, 0.5, 1.0):
            pos, tgt, focal, fstop, fdist, env_int, ev = cli._camera_for_shot(shot, u, u * 12.0)
            assert all(math.isfinite(x) for x in (*pos, *tgt, focal, fstop, fdist, env_int, ev))
            assert pos[1] >= 0.20 and math.dist(pos, tgt) > 0.4


def test_export_ply(tmp_path: Path) -> None:
    out_ply = tmp_path / "velvet.ply"
    written = cli.export_velvet_preview_ply(out_ply, max_fibers=800)
    assert written == out_ply and out_ply.stat().st_size > 10_000
    assert out_ply.read_bytes().startswith(b"ply\nformat binary_little_endian 1.0\n")
