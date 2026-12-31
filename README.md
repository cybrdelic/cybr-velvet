# cybr-velvet

**Invisible Presence obsidian velvet micro-pile memory film powered by [`cybr-grass`](https://github.com/cybrdelic/cybr-grass).**

A hybrid wall-to-wall SDF-sculpted obsidian velvet gallery floor (`3`-scale distance-faded plush fleece normal relief) layered seamlessly with `44,000` tapered foreground 3D micro-nap fibers (`0.25–1.4 mm`, `6,161,380` total tris) inside a minimalist Tadao Ando board-formed concrete gallery (`1.20×0.96 m` seams, `2×2` form-tie holes, recessed dark doorway alcove, skylight cove). A low `27.3°` raking silver-blue moonlight beam slices through a clerestory window with a vertical mullion bar onto nine continuous `cgSmax` smooth-union barefoot SDF bowls (concave plateau interior, grazing silver rims, 5 separated toes) and a sweeping S-curved brushed drag ribbon bracketed by darker raised velvet outer berms (`arc_err = 1.91e-11`, `0.000 mm` floor penetration, `tau = 14.0 s` recovery). Rendered at native `1920×1080 24 fps` (`scale=1.00`, `3` bounces, `AgX`) in CybrVybe Hardware RT + NVIDIA DLSS 4.5 Ray Reconstruction.

![Invisible Presence obsidian velvet cinema showcase](media/velvet_cinema.gif)

![Invisible Presence velvet 8-panel contact sheet](media/velvet_cinema_sheet.jpg)

## Measured Results
- **Physics (`288` frames @ `24 fps`):** `54.18 s` CPU bake | max arc-length error `1.91e-11` | floor pen `0.000 mm` | `mean_crush`: `0.0000 → 0.0298 → 0.0544 → 0.0409`
- **GPU Render (`1920×1080`, `DLSS_RR`, `scale=1.00`, `3` bounces):** avg **`89.53 ms` (`11.17 fps`)**, p95 **`134.33 ms`**, wall `122.4 s`
- **Audio (`velvet_audio.wav`):** procedural plush footsteps synced to the 9 step timestamps + stereo silk drag + gallery air (`rms -17.6 dBFS`, `peak -2.2 dBFS`, `I: -12.7 LUFS`, `LRA 14.3 LU`, `True Peak -1.9 dBFS`)
- **Output (`cybr_velvet_cinema.mp4`):** `7.3 MiB` (`7,670,430 B`), `h264 1920×1080 yuv420p bt709 24/1`, `aac 48 kHz stereo`, `12.0 s`
- **Showcase GIF (`media/velvet_cinema.gif`):** `5.19 MiB` (`512×288 @ 7 fps`)
- **Verification:** `pytest -v` — `5 passed` (`23.20 s`)

## Install & Usage

```powershell
# Pulls cybr-grass directly from GitHub
python -m pip install "git+https://github.com/cybrdelic/cybr-velvet.git"

# Standalone binary .ply preview (no cybrvybe-engine required)
cybr-velvet --export-ply out/velvet_preview.ply

# Full 1080p 24 fps RT + DLSS 4.5 RR render (requires film-grass.exe from cybr-grass)
cybr-velvet --mode lookdev --upscaler rr --scale 0.75 --bounces 3
cybr-velvet --mode master --upscaler rr --scale 1.00 --bounces 3 --cleanup-rgba
```

## License

MIT
