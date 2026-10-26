# χ analysis notation (central tendency & variability)

Canonical symbols for design-cell χ ratios in the full-paper analysis.
Equation generators that emit matching markdown:

- [`code/chi_variables/central_variability.py`](code/chi_variables/central_variability.py)
- [`code/chi_variables/mean_variance_adequacy.py`](code/chi_variables/mean_variance_adequacy.py)
- [`code/chi_ngboost/`](code/chi_ngboost/) (hierarchical Normal NGBoost: seed means and within-seed spread)
- [`code/chi_shap/`](code/chi_shap/) (SHAP / ALE / Friedman \(H\) of the three NGBoost heads)
- [`code/chi_ols/ceiling_heldout.py`](code/chi_ols/ceiling_heldout.py) (same-sample \(R^2\) ceilings)

`code/chi_qbm/` (LightGBM QBM) is legacy and not part of Paper 1.

**\(\log\) is the natural logarithm** everywhere in figures, tables and markdown (the paper text states this once). Do not write \(\ln\) in new Paper 1 labels.

Prefer word subscripts (\(\mu_{\mathrm{seeds}}\), \(\sigma_{\mathrm{within}}\)) over single-letter ones. Geomeans have no separate symbol: write \(\exp(\cdot)\) of the corresponding log-mean.

Do **not** use bare \(n\)/\(m\) or \(N\)/\(S\) for node/seed counts in new math or prose.

## Indices and counts

| Symbol | Meaning | Experiment value |
|--------|---------|------------------|
| \(i\) | node (spatial) index | \(i = 1,\ldots,N_{\mathrm{nodes}}\) |
| \(j\) | seed (realization) index | \(j = 1,\ldots,N_{\mathrm{seeds}}\) |
| \(N_{\mathrm{nodes}}\) | number of nodes | 101 |
| \(N_{\mathrm{seeds}}\) | number of seeds | 100 |

## Data

Fix one design cell and one metric. The data are \(\chi_{ij}\) (node \(i\), seed \(j\)) and the working scale is \(\log\chi_{ij}\).

Unless noted, means and variances are population forms (\(1/N\) normalization, ddof = 0) over finite \(\log\chi_{ij}\) only.

## Central tendency

| Symbol | Definition | CSV / code |
|--------|------------|------------|
| \(\mu_{\mathrm{seeds},j}\) | mean of \(\log\chi_{ij}\) over nodes at seed \(j\): \(N_{\mathrm{nodes}}^{-1}\sum_i \log\chi_{ij}\) | `mu_j` |
| \(\exp(\mu_{\mathrm{seeds},j})\) | seed geomean | `chi_geom_j` |
| \(\mu_{\mathrm{nodes},i}\) | mean of \(\log\chi_{ij}\) over seeds at node \(i\): \(N_{\mathrm{seeds}}^{-1}\sum_j \log\chi_{ij}\) | `nu_i` |
| \(\exp(\mu_{\mathrm{nodes},i})\) | node geomean | `chi_geom_i` |
| \(\mu\) | grand mean of all \(\log\chi_{ij}\) | `ln_chi_bar` |
| \(\exp(\mu)\) | overall geomean | `chi_geom` |
| \(\overline{\chi}\) | arithmetic mean of \(\chi_{ij}\) | `chi_mean` |
| \(\mathrm{median}_{ij}(\chi)\) | median of \(\chi_{ij}\) | `chi_median` |
| P10/P90 of \(\exp(\mu_{\mathrm{seeds},j})\), \(\exp(\mu_{\mathrm{nodes},i})\) | percentiles of seed/node geomeans | `G_seed_p10`, … |

On a complete balanced grid \(\mu\) is the mean of the \(\mu_{\mathrm{seeds},j}\) and also the mean of the \(\mu_{\mathrm{nodes},i}\).

## Variability

| Symbol | Meaning | CSV (rms form where noted) |
|--------|---------|----------------------------|
| \(\sigma^2\) | variance of all \(\log\chi_{ij}\) about \(\mu\) | `s_total` \(=\sigma\) |
| \(\sigma^2_{\mathrm{within},j}\) | within-seed variance: \(N_{\mathrm{nodes}}^{-1}\sum_i (\log\chi_{ij}-\mu_{\mathrm{seeds},j})^2\) | `s_W` \(=\sigma_{\mathrm{within},j}\) |
| \(\sigma^2_{\mathrm{within}}\) | pooled within-seed variance: mean of \(\sigma^2_{\mathrm{within},j}\) over seeds | `s_W_bar` \(=\sigma_{\mathrm{within}}\) |
| \(\sigma^2_{\mathrm{between}}\) | variance of the seed means \(\mu_{\mathrm{seeds},j}\) about \(\mu\) | `s_mu` \(=\sigma_{\mathrm{between}}\) |
| \(\sigma^2_{\mathrm{nodes},i}\) | across-seed variance at node \(i\) (appendix) | `s_B` \(=\sigma_{\mathrm{nodes},i}\) |
| \(\sigma^2_{\mathrm{nodes}}\) | mean of \(\sigma^2_{\mathrm{nodes},i}\) over nodes (appendix) | `s_B_bar` |
| \(\mathrm{Var}(\mu_{\mathrm{nodes}})\) | variance of the node means (appendix) | `s_nu` |

\(\sigma\), \(\sigma_{\mathrm{within}}\) and \(\sigma_{\mathrm{between}}\) are the square roots, in units of \(\log\chi\).

Main-text decomposition (one split):

\[
\sigma^{2} = \sigma^{2}_{\mathrm{within}} + \sigma^{2}_{\mathrm{between}}.
\]

This is exact because every seed has the same number of nodes and all variances use the \(1/N\) normalization. Fractions \(f_{\mathrm{within}}+f_{\mathrm{between}}=1\) (CSV `frac_W_seed`, `frac_mu`).

**The split belongs to a 200 m footprint** (\(N_{\mathrm{nodes}}=101\) nodes at 2 m). \(\mu_{\mathrm{seeds},j}\) is the footprint mean of seed \(j\) and \(\log\chi_{ij}-\mu_{\mathrm{seeds},j}\) the residual inside that footprint. For a laterally stationary field \(\sigma^2_{\mathrm{between}}=\sigma^2/n_{\mathrm{eff}}\), so \(\sigma^2_{\mathrm{between}}\) exists because the array is finite and shrinks toward zero as the footprint grows. \(\sigma_{\mathrm{between}}\) and \(\sigma_{\mathrm{within}}\) are properties of a 200 m site, not of the soil alone. Per-cell \(\sigma\), \(\sigma_{\mathrm{within}}\), \(\sigma_{\mathrm{between}}\) and \(n_{\mathrm{eff}}\) for rescaling: `chi_ngboost/variance_reconcile/footprint_by_cell.csv`.

Appendix only: the node split \(\sigma^{2}=\sigma^{2}_{\mathrm{nodes}}+\mathrm{Var}(\mu_{\mathrm{nodes}})\), fractions \(f_{\mathrm{nodes}}\), \(f_{\mu_{\mathrm{nodes}}}\) (`frac_B_node`, `frac_nu`). For a stationary field \(\mathrm{Var}(\mu_{\mathrm{nodes}})\approx 0\), so \(\sigma^2_{\mathrm{nodes}}\) restates \(\sigma^2\).

Diagnostic only: \(\sigma^{2}_{\mathrm{naive}} = \sigma^{2}_{\mathrm{within}}+\sigma^{2}_{\mathrm{nodes}}\), gap \(\sigma_{\mathrm{gap}}=\sigma_{\mathrm{naive}}-\sigma\) (`s_T_naive`, `s_T_gap`).

Interaction residual: \(R_{ij} = \log\chi_{ij} - \mu_{\mathrm{seeds},j} - \mu_{\mathrm{nodes},i} + \mu\), with \(\sigma^{2}_{R}\) / \(f_R\) (`s_interaction`, `frac_interaction`).

## Sample-size adequacy

Seed-blocked estimators (adequacy uses sample SD with ddof = 1 where stated). The \(s\) symbols below are local sample estimators of this section only.

| Symbol | Definition |
|--------|------------|
| \(\hat\mu_{\mathrm{seeds},j}\) | \(N_{\mathrm{nodes}}^{-1}\sum_{i} \log\chi_{ij}\) |
| \(\hat\mu\) | \(N_{\mathrm{seeds}}^{-1}\sum_{j}\hat\mu_{\mathrm{seeds},j}\) |
| \(s_\mu\) | sample SD of \(\{\hat\mu_{\mathrm{seeds},j}\}\) |
| \(\mathrm{SE}(\hat\mu)\) | \(s_\mu / \sqrt{N_{\mathrm{seeds}}}\) |
| \(\mathrm{RSE}(e^{\hat\mu})\) | \(\mathrm{SE}(\hat\mu)\) (delta method) |
| \(N_{\mathrm{seeds},\mu}(\varepsilon)\) | \(\lceil(s_\mu/\varepsilon)^2\rceil\) seeds for \(\mathrm{RSE}(e^{\hat\mu})\le\varepsilon\) |
| \(n_{\mathrm{eff}}\) | CosWM effective node count from ACF \(\rho(h)\) |
| \(s_j^2\) | per-seed sample var of \(\{\log\chi_{ij}\}_i\) (ddof=1) |
| \(\hat\sigma^2\) | \(N_{\mathrm{seeds}}^{-1}\sum_j s_j^2\) |
| \(s_{s^2}\) | sample SD of \(\{s_j^2\}\) |
| \(\mathrm{SE}(\hat\sigma^2)\) | \(s_{s^2}/\sqrt{N_{\mathrm{seeds}}}\) |
| \(N_{\mathrm{seeds},\sigma^2}(\varepsilon)\) | seeds for target \(\mathrm{RSE}(\hat\sigma^2)\le\varepsilon\) |

Effective size:

\[
n_{\mathrm{eff}}
= \frac{N_{\mathrm{nodes}}}{1+2\sum_{k=1}^{N_{\mathrm{nodes}}-1}\bigl(1-k/N_{\mathrm{nodes}}\bigr)\rho(k\,\Delta x)}.
\]

Do **not** treat \(N_{\mathrm{nodes}} N_{\mathrm{seeds}}\) samples as iid. Keep \(n_{\mathrm{eff}}\) as written (effective sample size, not a node count).

Two estimates of \(n_{\mathrm{eff}}\):

| Symbol | Definition | CSV |
|--------|------------|-----|
| \(n_{\mathrm{eff}}^{\mathrm{ACF}}\) | formula above with \(\rho\) fitted to demeaned single-seed profiles | `n_eff` (`chi_ols/spatial_in_ols/neff_by_cell.csv`) |
| \(n_{\mathrm{eff}}^{\mathrm{ens}}\) | \(\sigma^2/\sigma^2_{\mathrm{between}}\) (ensemble; reproduces \(\sigma^2_{\mathrm{between}}\) by construction) | `n_eff_implied` (`chi_ols/ceiling_heldout/neff_check_by_cell.csv`) |

Demeaning each profile removes the footprint-wide variance that forms \(\sigma^2_{\mathrm{between}}\), so \(n_{\mathrm{eff}}^{\mathrm{ACF}}>n_{\mathrm{eff}}^{\mathrm{ens}}\) and \(\sigma^2/n_{\mathrm{eff}}^{\mathrm{ACF}}<\sigma^2_{\mathrm{between}}\). The agreement check is in `chi_ols/ceiling_heldout/summary.md`; rescaling to another aperture uses \(n_{\mathrm{eff}}^{\mathrm{ens}}\).

## \(R^2\) ceilings on held-out seeds (Paper 1, `chi_ols/ceiling_heldout.py`)

| Claim (CSV `claim`) | Target | θ-only prediction | Ceiling noise |
|-------|--------|-------------------|---------------|
| seed mean (`seed_mean`) | \(\mu_{\mathrm{seeds},j}\) | \(\hat\mu(\theta)\) | \(\sigma^2_{\mathrm{between}}\) |
| single node (`single_Y`) | \(\log\chi_{ij}\) | \(\hat\mu(\theta)\) | \(\sigma^2=\sigma^2_{\mathrm{within}}+\sigma^2_{\mathrm{between}}\) |
| within-seed spread (`ln_s_W`) | \(\log\sigma_{\mathrm{within},j}\) | \(\hat m(\theta)\) | between-seed variance of \(\log\sigma_{\mathrm{within},j}\) |

\(\sigma^2_{\mathrm{within}}/n_{\mathrm{eff}}\) is not a second noise term of the seed-mean claim: \(\sigma^2_{\mathrm{between}}\approx\sigma^2/n_{\mathrm{eff}}\) already is that quantity. The ceiling is the \(R^2\) of the oracle predicting the true cell mean, computed on the same held-out seeds as the model \(R^2\) (node sums from \(\sum_i(\log\chi_{ij}-c)^2=N_{\mathrm{nodes}}[\sigma^2_{\mathrm{within},j}+(\mu_{\mathrm{seeds},j}-c)^2]\)). A seed bootstrap (same resampled seeds in every cell, bias-shifted percentiles) gives intervals on \(R^2\), the ceiling, the gap and the efficiency. An efficiency above 1 is read only through its interval.

## Legacy reliability ceiling (`chi_ols/r2_ceiling.py`; not used in Paper 1)

Across design cells \(k = 1,\ldots,K\) (\(K = 243\)), let \(\bar Y_k\) be the cell mean of \(Y=\log\chi\) and \(s^2_k\) the within-cell sample variance (node×seed draws in cell \(k\)).

| Symbol | Definition | CSV / code |
|--------|------------|------------|
| \(\sigma^{2}_{\mathrm{signal}}\) | \(\mathrm{Var}_k(\bar Y_k)\) | `sigma2_signal` |
| \(\sigma^{2}_{\mathrm{noise}}\) | \(\mathrm{mean}_k(s^2_k)\) | `sigma2_noise` |
| \(R^2_{\mathrm{ceiling}}\) | \(\sigma^{2}_{\mathrm{signal}}/(\sigma^{2}_{\mathrm{signal}}+\sigma^{2}_{\mathrm{noise}})\) | `reliability_ceiling` |
| efficiency | \(R^2_{\mathrm{model}} / R^2_{\mathrm{ceiling}}\) | `efficiency` |

Scopes (`scope` column): **between** uses the center node with the \(N_{\mathrm{seeds}}\) seeds as replicates; **within** uses one seed with the \(N_{\mathrm{nodes}}\) nodes as replicates; **full** pools node×seed draws. Model efficiency is always taken against the ceiling of the same scope.

## Hierarchical NGBoost (`chi_ngboost/hierarchy.py`)

Paper 1 uses one distributional model family: Normal NGBoost. No QBM result appears in Paper 1.

\[
\log\chi_{ij}=\mu(\boldsymbol\theta)+(\mu_{\mathrm{seeds},j}-\mu)+(\log\chi_{ij}-\mu_{\mathrm{seeds},j}).
\]

Two NGBoost fits on the five design factors, one row per (cell, seed):

| Model | Target | Location head | Scale head | Code |
|-------|--------|---------------|------------|------|
| seed mean | \(\mu_{\mathrm{seeds},j}\) | \(\mu(\boldsymbol\theta)\) | \(\sigma_{\mathrm{between}}(\boldsymbol\theta)\) | `chi_ngboost/train_seed_mean.py` |
| within-seed spread | \(\log\sigma_{\mathrm{within},j}\) | \(m(\boldsymbol\theta)=\mathrm{E}[\log\sigma_{\mathrm{within},j}]\) | \(v(\boldsymbol\theta)=\mathrm{SD}[\log\sigma_{\mathrm{within},j}]\) | `chi_ngboost/train_spread.py` (`within`) |

The three attribution heads (every results figure has these three panels). All three are on the scale of \(\log\chi\), the same scale as the variance split:

| Head (code key) | Meaning | Source |
|------|---------|--------|
| \(\mu\) (`mu`) | site-average response | location head of the seed-mean model |
| \(\sigma_{\mathrm{between}}\) (`sigma_between`) | between-seed SD of the site average | scale head of the seed-mean model |
| \(\sigma_{\mathrm{within}}\) (`sigma_within`) | RMS within-seed SD across the site | \(\exp(m+v^2)\) from the \(\log\sigma_{\mathrm{within},j}\) model |

With \(\log\sigma_{\mathrm{within},j}\sim\mathcal N(m,v^2)\), where \(v\) is the NGBoost Normal `dist.scale` (a standard deviation of \(\log\sigma_{\mathrm{within},j}\), not a variance),

\[
\sigma^2_{\mathrm{within}}=\mathrm{E}[\sigma^2_{\mathrm{within},j}]=\exp(2m+2v^2),
\]

so \(\sigma_{\mathrm{within}}=\sqrt{\mathrm{E}[\sigma^2_{\mathrm{within},j}]}=\exp(m+v^2)\), not \(\exp(m)\). It is also not the lognormal mean of the standard deviation, \(\mathrm{E}[\sigma_{\mathrm{within},j}]=\exp(m+v^2/2)\): the variance sum needs the second moment, and squaring \(\exp(m+v^2/2)\) would understate the within term. The model-implied total is \(\hat\sigma^2=\hat\sigma^2_{\mathrm{between}}+\hat\sigma^2_{\mathrm{within}}\) (`chi_ngboost/variance_reconcile.py`). The training targets are unchanged; only the reported heads moved from the log-SD scale to the SD scale.

A Normal has one scale, so \(q_{0.95}-\mu=\mu-q_{0.05}=1.645\,\sigma_{\mathrm{between}}\). Upper and lower tails are not separately attributable; the heads are dispersions. The one-sided check is empirical: held-out fraction below \(q_{0.05}\) and above \(q_{0.95}\), each against 0.05 (`chi_ngboost/tail_rates.py`).

f0 within-seed spread is not modelled. f0 is picked on a 1000-point log grid from 0.1 to 10 Hz (\(\Delta\log f=\log 100/999=0.0046\)), so \(\sigma_{\mathrm{within},j}\) for f0 is at the frequency resolution and is exactly zero whenever all nodes pick the same bin (`chi_variables/f0_resolution.py`).

Appendix spread model (`train_spread.py`, `between`): target \(\log\sigma_{\mathrm{nodes},i}\), one row per (cell, node).

| Symbol | Definition | CSV / code |
|--------|------------|------------|
| \(\phi_j\) | SHAP attribution for feature \(j\) of one head | `shap_*` CSVs |
| Friedman \(H\) | pairwise interaction strength of one head | `chi_shap/plot_interactions.py` |

ALE is evaluated only at the three observed factor levels. SHAP and ALE are evaluated on the 243-cell design grid (each cell weighted equally).

### Code mapping

Python identifiers and CSV names keep their historical forms; only **displayed** math, labels and markdown use the symbols above.

| Math | Python / CSV |
|------|----------------|
| \(N_{\mathrm{nodes}}\), \(N_{\mathrm{seeds}}\) | `N_NODES`, `N_SEEDS`, `n_nodes`, `n_seeds` |
| \(\log\chi_{ij}\) | `Y`, `log_response(...)` |
| \(\mu_{\mathrm{seeds},j}\), \(\mu_{\mathrm{nodes},i}\), \(\mu\) | `mu_j`, `nu_i`, `ln_chi_bar` |
| \(\exp(\mu_{\mathrm{seeds},j})\), \(\exp(\mu_{\mathrm{nodes},i})\), \(\exp(\mu)\) | `chi_geom_j`, `chi_geom_i`, `chi_geom`, `G_seed_*`, `G_node_*` |
| \(\sigma\), \(\sigma_{\mathrm{within}}\), \(\sigma_{\mathrm{between}}\) | `s_total`, `s_W_bar`, `s_mu` (also `sigma_total`, `s_W_rms`, `sigma_mu`) |
| \(\sigma_{\mathrm{within},j}\), \(\sigma_{\mathrm{nodes},i}\) | `s_W`, `s_B` |
| \(f_{\mathrm{within}}\), \(f_{\mathrm{between}}\), \(f_{\mathrm{nodes}}\), \(f_{\mu_{\mathrm{nodes}}}\) | `frac_W_seed`, `frac_mu`, `frac_B_node`, `frac_nu` |
| \(\log\sigma_{\mathrm{within},j}\) target | `Z` / `Z_W`, claim `ln_s_W` |
| heads \(\mu\), \(\sigma_{\mathrm{between}}\), \(\sigma_{\mathrm{within}}\) | `mu`, `sigma_between`, `sigma_within` |
| required seeds | `S_req_*`, `adequate_mean_S100`, … |

## Intensity measures and design cells

| Symbol | Meaning |
|--------|---------|
| \(\boldsymbol{\theta}_k\) | design-factor vector for cell \(k\) (Vs1, Height, CoV, \(r_H\), \(a_{HV}\)) |
| \(\chi_{ij}(\boldsymbol{\theta}_k)\) | peak TF or IM at node \(i\), seed \(j\) in cell \(k\) |
| \(\chi^{\mathrm{1D}}\) | 1D reference (same \(H\), \(V_{s1}\)) |
| \(\chi^N_{ij}\) | \(\chi_{ij}/\chi^{\mathrm{1D}}\) (CSV columns `*_ratio`) |

The spectral ordinate column is stored as `PSA_ratio` in HDF5 but labeled **SA** in figures/tables: SA at the 1D fundamental (\(T_0=4H/V_{s1}\)). Peak picking and Appendix 2 live under [`appendix_im/`](appendix_im/).

## Paper 2 (spatial structure)

Paper 2 scripts (`chi_spatial/`) have not had the notation pass and still display the legacy forms \(Y=\ln\chi\), \(\nu_i\), \(s_{B,i}\), \(N_x\), \(N_s\). Map: \(Y\to\log\chi\), \(\nu_i\to\mu_{\mathrm{nodes},i}\), \(s_{B,i}\to\sigma_{\mathrm{nodes},i}\), \(N_x\to N_{\mathrm{nodes}}\), \(N_s\to N_{\mathrm{seeds}}\), \(\ln\to\log\).

### Between-seed spatial coherence (`chi_spatial/spatial_coherence.py`)

Distinct from lag-ACF in `spatial_acf.py` (within-seed spatial structure of one realization).

| Symbol | Definition |
|--------|------------|
| \(C_{ik}\) | \(\frac{1}{N_{\mathrm{seeds}}}\sum_j (\log\chi_{ij}-\mu_{\mathrm{nodes},i})(\log\chi_{kj}-\mu_{\mathrm{nodes},k})\) |
| \(\rho_{ik}\) | \(C_{ik}/(\sigma_{\mathrm{nodes},i}\,\sigma_{\mathrm{nodes},k})\) |
| \(R\) | \([\rho_{ik}]\in\mathbb{R}^{N_{\mathrm{nodes}}\times N_{\mathrm{nodes}}}\) |
| \(\bar\rho(h)\) | mean of \(\rho_{ik}\) over node pairs with \(\lvert x_i-x_k\rvert=h\) (ensemble estimator, no spatial demeaning) |

### Paper 2 spatial quantities

| Symbol | Definition | Code |
|--------|------------|------|
| \(\bar\rho(h)\) sign check | per-cell sign of \(\bar\rho(100\,\mathrm m)\), seed-bootstrap SE, demeaning control | `chi_spatial/hole_sign_check.py` |
| \(\lambda_0\) | \(4H\) (quarter-wavelength column) | `chi_spatial/kernel_collapse.py` |
| \(h_{95}\) | lag where the BIC-best kernel falls to 0.05 | same |
| BIC | \(\mathrm{AIC}-2k+k\log n_{\mathrm{bins}}\), \(k=2\) (Exp, Gauss), 4 (CosWM) | same |
| \(\gamma_{ik}(f)\) | \(\bar S_{ik}/\sqrt{\bar S_{ii}\bar S_{kk}}\) of surface acceleration; ensemble (seed-averaged) and per-record lagged | `chi_spatial/lagged_coherency.py` |
| \(D(h)\) | \(\log\chi_{ij}-\log\chi_{kj}\), \(\lvert x_i-x_k\rvert=h\) (differential amplification) | `chi_spatial/differential_amplification.py` |

## Calibration and explainability

| Symbol / tool | Role | Code |
|---------------|------|------|
| CRPS | sharpness of predictive Normal | `chi_ngboost/calibration_crps_pit.py` |
| PIT | calibration histogram of \(\Phi((y-\mu)/\sigma)\) | same |
| One-sided tail rates | held-out fraction below \(q_{0.05}\) / above \(q_{0.95}\) | `chi_ngboost/tail_rates.py` |
| Leave-cell-out | validation on held-out design cells | `chi_ngboost/leave_cell_out.py` |
| ALE | accumulated local effects (marginal) | `chi_shap/ale_effects.py` |
| Friedman \(H\) | pairwise interaction strength | `chi_shap/plot_interactions.py` |

Optional symbolic regression of NGBoost surfaces: `chi_sr/` (not required for the main outline).
