# cybr-velvet

**Invisible Presence obsidian velvet micro-pile memory film powered by [`cybr-grass`](https://github.com/cybrdelic/cybr-grass).**

`44,000` tapered obsidian velvet micro-pile fibers (`6,160,884` tris) densely packed across a minimalist brutalist concrete gallery floor sliced by a diagonal shaft of cold silver-blue clerestory moonlight. Nine anatomical barefoot SDF impressions (heel, arch, ball, 5 toes) plus a sweeping curved drag arc brush the velvet flat (`arc_err = 1.28e-13`, `0.000 mm` floor penetration) and slowly exhale back upright under `72 Hz` viscoelastic recovery (`tau = 14.0 s`). Zero emission — pure physical `bsdf.glsl` Charlie sheen gated by crush mask via `surf.metallic`, rendered at `1920×1080 24 fps` in CybrVybe RT + NVIDIA DLSS 4.5 Ray Reconstruction (`scale=0.67`, `3` bounces, `AgX`).

![Invisible Presence obsidian velvet cinema showcase](media/velvet_cinema.gif)

![Invisible Presence velvet 8-panel contact sheet](media/velvet_cinema_sheet.jpg)

## Measured Results
- **Physics (`288` frames @ `24 fps`):** `48.76 s` CPU bake | max arc-length error `1.28e-13` | floor pen `0.000 mm` | `mean_crush`: `0.0000 → 0.0435 → 0.0345` (viscoelastic exhale)
- **GPU Render (`1920×1080`, `DLSS_RR`, `scale=0.67`, `3` bounces):** avg **`106.09 ms` (`9.43 fps`)**, p95 **`158.64 ms`**, wall `71.6 s`
- **Audio (`velvet_audio.wav`):** procedural plush footsteps synced to step timestamps + stereo silk drag + gallery resonance (`rms -17.64 dBFS`, `peak -2.2 dBFS`, `I: -12.7 LUFS`, `LRA 14.2 LU`, `Peak -1.7 dBFS`)
- **Output (`cybr_velvet_cinema.mp4`):** `8.9 MiB`, `h264 1920×1080 bt709 24/1`, `aac 48 kHz stereo`, `12.0 s`
- **Verification:** `python -m pytest -v` — `5 passed` (`2.35 s`)

## Install & Usage

```powershell
# Pulls cybr-grass directly from GitHub
python -m pip install "git+https://github.com/cybrdelic/cybr-velvet.git"

# Standalone binary .ply preview (no cybrvybe-engine required)
cybr-velvet --export-ply out/velvet_preview.ply

# Full 1080p 24 fps RT + DLSS 4.5 RR render (requires film-grass.exe from cybr-grass)
cybr-velvet --mode lookdev --upscaler rr --scale 0.67 --bounces 3
cybr-velvet --mode master --upscaler rr --scale 0.67 --bounces 3 --cleanup-rgba
```

## License

MIT
