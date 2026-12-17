# Sobol spatial campaign

64 truncated Sobol points × 150 random-field seeds. The rejection sample that dropped a raw point and shifted the rest is not this interior. The 43 boundary soils are the legacy set used in the report and the slides. The layout matches the full paper: analysis code, then figures.

| Path | Role |
|------|------|
| [`analysis/code/`](analysis/code/) | Estimators, the 64 × 150 manifest builder, one-solve runner, Stampede packing, surface summaries |
| [`analysis/manifest/manifest_64x150.csv`](analysis/manifest/manifest_64x150.csv) | One row per point and seed (9,600 rows). Points 0–63. `H_discretized` and `f0_mesh` are what the mesh and the emulator use |
| [`analysis/tables/`](analysis/tables/) | Tables written once surface files exist, plus the buffer comparison numbers |
| [`analysis/BUFFER_ACF_CONTEXT.md`](analysis/BUFFER_ACF_CONTEXT.md) | What the oscillatory autocorrelation on the gate column means, and what to carry into the campaign |
| [`figures/`](figures/) | Preliminary figures: Sobol distribution, domain sections, 200 m vs 500 m buffer |
| [`run_all.sh`](run_all.sh) | Rebuilds the manifest and summarizes surface files |
| [`stampede_campaign.sh`](stampede_campaign.sh) | First experiment: point 23 × 150 seeds. Prints the `sbatch` line and does not submit |

Figures and tables are also copied to Box:

`/mnt/box/GIG Lab - UC Berkeley/Projects/Statistical Analysis/Spatial/`

That folder is a sibling of `complete/`. The 100-seed factorial Paper 2 figures stay in `complete/full_paper/figures/chi_spatial/`.

`estimators.py` at this folder's root re-exports `analysis/code/estimators.py`. The factorial `chi_spatial` scripts import that path, so the two papers share one autocorrelation and one between-seed correlation.

## Run

```bash
bash statistical_analysis/spatial/run_all.sh
.venv/bin/python statistical_analysis/spatial/figures/sobol_distribution.py
.venv/bin/python statistical_analysis/spatial/figures/domain_sections.py
.venv/bin/python statistical_analysis/spatial/figures/buffer_comparison.py
.venv/bin/python statistical_analysis/spatial/figures/buffer_intensity.py
```

`run_all.sh` rebuilds the manifest, copies it to Box, and then looks for surface files. Until those exist it exits 2 and names the missing rows.

The Stampede3 sequence, each stage only after the previous one looks good:

1. One Sobol point × 150 seeds. Point 23 of this truncated interior. The 200 m buffer gate was the old filtered point 23, a different soil. This is the file to run now.
2. Points 0–63 × 150 seeds (`stampede_pilot.sh`).
3. Boundary points, the legacy 43. That stage is not queued. The Sobol boundary list is a different set; the report and the slides still quote the legacy hours.

```bash
bash statistical_analysis/spatial/stampede_campaign.sh
```

The buffer is 200 m. Packing uses 3.1 GB at H = 95 m, the upper end of the gate peak, scaled by depth, with headroom on the node. Solves share the node. The script prints the `sbatch` line and does not submit it. At 24 solves per node the hour model is about 4,840 SU, and the Stampede balance on 2 Nov was 2,196 SU.

## Preliminary figures

- `figures/sobol_distribution/sobol_distribution.png` — the 64 interior Sobol points and the 43 adopted boundary cells on the six design factors. Diagonal panels are marginal counts. Blue is interior, red is boundary. The open marker is point 23, the first experiment.
- `figures/sobol_distribution/sobol_derived.png` — the same 64 + 43 soils on impedance \(V_{S2}/V_{S1}\), \(r_V = r_H/a_{HV}\), and nominal \(f_0 = V_{S1}/(4H)\). The open marker is point 23.
- `figures/sections/domain_sections.png` — the same point-23 soil with a 500 m buffer and a 200 m buffer. The random-field seed is 23, the seed the pad solves used.
- `figures/buffer_comparison/buffer_200_vs_500.png` — surface PGA, station relative RMS, and the 200 m minus 500 m acceleration. The yellow bands are the 100 m insets outside the measurement window (x = 100–1900 m).
- `figures/buffer_comparison/buffer_ia_f0_tf.png` — \(I_a\), fundamental \(f_0\), and \(|TF|\) at that peak, plus the centre transfer function. \(|TF|\) is the surface motion over the injected Ricker.
- `figures/buffer_comparison/buffer_sa.png` — 5%-damped SA\((T)\) at the centre and at the edge. The along-line panel is the Ricker period, 0.33 s. The ratio panel is that period, \(T_0\), and \(2T_0\).
- `figures/buffer_comparison/buffer_acf.png` — biased autocorrelation of \(\log\) PGA, \(I_a\), \(f_0\), \(|TF|\), and SA at 0.33 s, \(T_0\), and \(2T_0\), on the measurement window x = 100–1900 m. Lags run to the 900 m aperture. The dashed line is \(\rho = 0.05\).
