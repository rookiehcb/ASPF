# ASPF: Experimental protocol and additional results

**Level-Offset Decoupling for Radio Map-Assisted Multi-Horizon RSRP Forecasting in Urban Rail Communications**

Chuanbo Hu, Bing Bu, Jingda Gao, and Sisi Wang

This document records experimental settings and additional comparisons for ASPF. Core denotes R1–R3, Five denotes R1–R5, and Mismatch denotes the 693 persistent-mismatch origins in R5. The railway measurement records are subject to data-sharing restrictions. Implementation: [ASPF](https://github.com/rookiehcb/ASPF).

## Experimental configurations

### Motion estimation

The IMM uses the state vector of along-track position, signed velocity and acceleration. The one-second transition matrices, in CV, CA and low-speed order, are

$$F_{CV}=\begin{bmatrix}1&1&0\\0&1&0\\0&0&0.2\end{bmatrix},\quad F_{CA}=\begin{bmatrix}1&1&0.5\\0&1&1\\0&0&1\end{bmatrix},\quad F_{LS}=\begin{bmatrix}1&0.75&0\\0&0.82&0\\0&0&0.1\end{bmatrix}.$$

Initial mode probabilities are (0.4, 0.5, 0.1). The mode transition matrix is

$$\begin{bmatrix}0.94&0.04&0.02\\0.04&0.94&0.02\\0.03&0.05&0.92\end{bmatrix}.$$

Position and velocity observation noise variances are 9 and 6.25. Acceleration-noise candidates are 0.05, 0.4 and 2.0, selected by horizon using reference-run position MAE. The implementation uses recursive filtering, including reinitialization after sustained position gaps as implemented in `src/aspf/motion.py`. The core position MAEs (m) were 10.41, 38.90 and 92.01 for IMM, compared with 30.85, 95.79 and 184.44 for CV extrapolation at 10, 20 and 30 s. CA was more accurate at the two shorter horizons, whereas IMM achieved the lowest 30 s error.

### Forecasting model selection and training

The final direct and residual HGB branches each use the following six candidates, selected independently on reference-validation MAE averaged across horizons.

| Min. leaf size | Max. leaves | Learning rate | Iterations | L2 penalty |
|---:|---:|---:|---:|---:|
| 4 | 7 | 0.05 | 90 | 1 |
| 8 | 15 | 0.05 | 120 | 3 |
| 16 | 7 | 0.08 | 80 | 1 |
| 30 | 15 | 0.04 | 160 | 10 |
| 50 | 7 | 0.055 | 90 | 10 |
| 100 | 7 | 0.055 | 90 | 10 |

The six additional engineered-feature HGB candidates are (2, 7, 0.055, 100, 1), (5, 15, 0.045, 150, 3), (10, 31, 0.04, 160, 6), (15, 15, 0.025, 240, 5), (30, 31, 0.035, 180, 15), and (65, 15, 0.035, 180, 25). The HGB implementation and extended search are documented in `src/aspf/models.py`.

| Comparison | Candidate configurations per fold |
|---|---:|
| Final HGB branches | 6 each |
| Extended engineered HGB | 12 |
| MLP, OLinear, XLinear, TimeXer | 14 base + 4 fusion variants each |
| CrossLinear | 8 |
| Sequence HGB | 12 |
| DAG | 16 |
| TiDE | 6 |
| Proceed | Fixed backbone |

The four additional fusion variants are obtained by testing two fusion variants for each of the two best base configurations. The matched-input neural backbone searches use seed 2026 for selection and seeds 2026, 2027 and 2028 for evaluation; training uses up to 200 epochs with patience 20. The neural models use their core architectures with task-specific fusion heads for additional features. OLinear's orthogonal bases are fitted on the fitting subset. Sequence HGB uses a flattened 210-dimensional input. DAG supervises predictions at 10, 20 and 30 s.

TiDE uses 25–35 epochs and early-stopping patience 6. Proceed uses a fixed 32-unit GELU backbone and 30 training epochs, with pooled validation MAE for checkpoint selection. Both use AdamW, batch size 128, and seeds 7, 23 and 2026. Proceed performs one SGD update (learning rate 0.0005) per batch of newly available complete targets and resets its state between runs. All three horizon targets must have arrived before updating; actual availability indices are used when they differ from the nominal one-second grid.

Original direct HGB and TiDE pool validation origins across reference runs, as does Proceed for checkpoint selection. Offset-centered HGB and matched-input backbone comparisons weight reference runs equally. Outer evaluation computes metrics within each run, seed and horizon before averaging seeds within runs and runs equally. Matched-configuration controls share configurations, training protocols and seeds. Per-fold fitting and hyperparameter selection use reference runs. The four branch combinations were compared on R1–R5; the dual-HGB design had the lowest five-run H30 MAE.

Further implementation/configuration resources include [`PAPER_EXPERIMENTS.md`](PAPER_EXPERIMENTS.md), [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`native_s2.json`](../configs/native_s2.json) and [`mlp_f3_fixed.json`](../configs/mlp_f3_fixed.json). The experimental environment used Python 3.9.23, scikit-learn 1.6.1 and PyTorch 2.8.0+cu129.

## Data and evaluation protocol

### Measurement archive and recording selection

The archive contains 432,091 records from 24 files. The onboard RF measurement path used a splitter between the antenna and combiner; train operating information was obtained from the vehicle on-board controller via the terminal access unit. The shortest recorded acquisition intervals were 50 ms for radio observations and 200 ms for operational data. The selected line section is part of Phase I (approximately 43.7 km, 24 stations, six-car Type-A trains, maximum design operating speed 120 km/h).

| Recording category | Files | Forecast origins in the primary or supplementary evaluation |
|---|---:|---:|
| Primary long runs R1–R5 | 5 | 6,050 |
| Supplementary segments R6–R7 | 2 | 360 |
| Other recordings with no valid position | 6 | — |
| Other recordings with one distinct valid position | 4 | — |
| Other recordings with multiple distinct valid positions | 7 | — |
| Total | 24 | 6,410 |

The five long runs provide the primary accuracy evaluation. The two supplementary segments extend the routing analysis to 6,410 forecast origins.

R1–R3 use leave-one-run-out evaluation, with the other two runs as references. R4–R7 use R1–R3 as references. Each reference run is excluded from its own feature-construction map. Within each reference run, the 80% boundary $B$ separates fitting origins ($t+30 < B-29$) from validation origins ($t\ge B$), so their input and target windows are disjoint. Common forecast origins require a complete 30 s RSRP history, valid targets at all three horizons, at least three recent map residuals, valid positions at $t$ and $t-5$, supported map endpoints, and current speed above 1 m/s.

### Preprocessing, features and state labels

- PCI observations are aggregated by their median within each second. Historical features and state triggers use the aggregated values. For reference support and branch selection, finite values in [0, 503] are rounded to the nearest integer (ties to even). Missing or out-of-range current values select the residual branch.
- History comprises six channels over 30 s, with a time-match indicator equal to one on the aligned grid and zero after standardization. The engineered vector contains 180 time-major historical features, six endpoint features and twelve segment statistics. Segment map support is checked at one-second intervals; a missing map value marks all four statistics of that segment as missing. The direct branch zero-fills missing standardized history/endpoint entries and leaves segment statistics in original units; the residual branch standardizes all features and zero-fills missing standardized entries.
- Direct target statistics use valid fitting-set historical RSRP. Residual target statistics pool fitting-set residual targets across horizons. Both branches share their respective target centers and scales across horizons with a scale floor of 0.1 dB. All-missing channels in the common residual implementation use center zero and scale one.
- Online bias correction uses $S_{t,h}+\alpha_t b_t$. Let $p$ denote the fraction of valid recent residuals sharing the sign of $b_t$, and let $q_{95},q_{99}$ be the reference percentiles from cross-fitted eligible reference origins. Then $s=\max(q_{99}-q_{95},0.5)$ dB and $\alpha_t=p\operatorname{sigmoid}(\operatorname{clip}(4(|b_t|-q_{95})/s,-30,30))$.

State labels are determined using observations available at the forecast origin. A valid offset requires at least three finite residuals in the most recent 10 s (including the origin). Sign consistency is the fraction of finite residuals sharing the median sign; the sign fraction is set to zero when the median is zero. The amplitude threshold is the 95th percentile of pooled eligible H10 reference-origin offset magnitudes. The jump threshold is the 99th percentile of pooled finite absolute 10 s differences of median residuals over the reference series. Reference maps exclude the reference run itself for calibration.

| State | Rule and priority |
|---|---|
| Transition | Highest priority. New finite PCI persists for three consecutive seconds immediately following a different finite PCI; or the absolute 10 s change in the median residual exceeds the jump threshold for two consecutive seconds (one trigger per continuous high streak). The trigger and subsequent 20 s are marked as transition. |
| Persistent mismatch | Offset magnitude exceeds the amplitude threshold and sign fraction is at least 0.8 for 10 consecutive seconds. Invalid data or gaps reset the streak. |
| Stable | Finite offset magnitude within the amplitude threshold. |
| Unclassified | Remaining instances. |

The five long runs contain 709 persistent-mismatch origins. The Mismatch evaluation uses the 693 origins in R5. The selector uses 692 residual routes and one direct route in that subset. Across the five long runs, the original direct/residual routing counts are 5,276/774; across all seven recordings they are 5,636/774. State labels do not enter the branch selector.

Fig. 3 uses Gaussian density estimation with a bandwidth of 4 dB. Fig. 7 uses equal run and equal within-run seed weights; positive exceedance curves terminate at the maximum observed error for each method.

## Additional mechanism controls

The paired experiments use a common residual target and reconstruction. DAG's native temporal branch has a weight of 0.2 and restores the sample mean; the explicit weighted mean is removed for both residual variants. Its auxiliary loss supervises supplied future covariates and historical endogenous reconstruction. The standard matched experiments retain this loss. The fixed-configuration DAG pair in Table V and Fig. 8(b)–(c) uses sequence covariates and the same model configuration, training protocol, residual target and map-based reconstruction for both input representations. Its results are means over seeds 2026, 2027 and 2028. The seed ranges refer to this matched pair. The separate-selection comparison chooses configurations independently on reference validation data; the auxiliary-loss control removes that loss in both variants.

| DAG comparison | Uncentered (dB) | Offset-centered (dB) |
|---|---:|---:|
| Fixed configuration (Table V; three-seed mean) | 10.943 | 7.878 |
| Reported range across the same three seeds | 8.565–13.154 | 7.850–7.892 |
| Separately validation-selected configurations | 10.943 | 8.003 |
| Fixed configuration, auxiliary loss disabled | 10.811 | 7.877 |

The direct sequence-input HGB and DAG had signed mismatch errors of 30.776 and 16.963 dB. For uncentered residual prediction, the signed errors were 6.991 and 5.270 dB; after offset centering they were −0.873 and −1.474 dB. The core-run accuracy trade-off is documented in Table V. The 60 s paired block resampling used 2,500 draws; the descriptive 95% intervals for the H30 MAE reductions within the R5 mismatch sequence were 2.806–5.888 dB (sequence HGB) and 1.917–4.051 dB (DAG).

With the map, covariates, valid-data support and fitted predictors fixed, numerical tests applied historical RSRP shifts of −30, −10, 0, 10 and 30 dB. Maximum numerical equivariance errors were $5.68\times 10^{-14}$ dB for engineered residual HGB and $4.26\times 10^{-14}$ dB across the tested sequence HGB and DAG configurations. This numerical test concerns the residual predictor under the proposition's assumptions.

## Additional sensitivity and recovery analysis

All errors below are H30 MAE in dB. Each row is a separate experimental comparison.

| Control and evaluation scope | Reference | Modified |
|---|---:|---:|
| Temporal HGB → position-informed HGB (Core) | 6.102 | 5.926 |
| Position-informed HGB → add future map values (Core) | 5.926 | 4.417 |
| Map permutation, preserving support and retraining (Core) | 4.465 | 6.238 |
| Add segment statistics to direct branch of correction-based ASPF (Core; whole framework evaluated) | 4.588 | 4.282 |
| Current residual instead of median in centering and reconstruction (Five; retrained/reselected) | 4.647 | 4.649 |
| Remove segment statistics only from the residual branch (Five; retrained/reselected) | 4.647 | 4.631 |
| Current-residual fixed-target control: uncentered → centered (Mismatch) | 25.436 | 7.151 |
| Current-residual fixed-target control (Core) | 4.591 | 4.762 |
| Unconditional map adjustment → centered residual HGB (Mismatch) | 8.138 | 7.179 |
| Online bias correction → ASPF (Mismatch) | 8.131 | 7.103 |
| Correction-based ASPF → ASPF with learned residual (Mismatch; same direct branch and selector) | 8.068 | 7.103 |
| Correction-based ASPF → ASPF with learned residual (Five; same direct branch and selector) | 4.772 | 4.647 |

When future map values and their validity channels are removed from sequence learners (the residual reconstruction still uses the map), the independently validation-selected mismatch MAE changes by +0.463 dB for direct HGB, +3.465 dB for direct DAG, +0.138 dB for centered residual HGB and −0.176 dB for centered residual DAG. Separate-channel and shared-offset centering yield similar errors in the controlled HGB map-reconstruction comparison (Table IV). The following comparisons isolate the centering representation under a fixed offset-adjusted map reconstruction $S_{t,h}+b_t$ and residual target $y_{t+h}-S_{t,h}-b_t$:

| Predictor and control (Five; H30 MAE, dB) | Separate-channel or RSRP-median centering | Map-offset centering |
|---|---:|---:|
| Complete dual-HGB framework, same direct predictions and PCI selector | 4.660 | 4.647 |
| Standalone DAG sequence residual predictor, fixed configuration and seeds | 5.700 | 5.758 |

In the HGB control, ordinary centering subtracts the recent RSRP median from RSRP and $b_t$ from the map residual; map-offset centering subtracts $b_t$ from both channels. Both residual predictors use the matched HGB configuration in Table IV. Their existing predictions are combined with the same direct predictor and PCI selector. In the DAG control, only the historical RSRP channel is centered: by its recent median or by $b_t$. The DAG learners are retrained with the same configurations and seeds, and the map-offset result is the centered Table V row (Five H30).

### R5 recovery

The following groups distinguish forecast origins and 30 s target times relative to the observed recovery. The first three rows partition the mismatch subset; the first 30 s starting at recovery include the recovery-second origin.

| Evaluation group | Origins | Direct HGB | Residual HGB | ASPF |
|---|---:|---:|---:|---:|
| Mismatch: origin and target both before recovery | 662 | 31.790 | 5.008 | 5.008 |
| Mismatch: origin before recovery; target at/after recovery | 30 | 5.580 | 53.438 | 53.438 |
| Mismatch: origin at recovery | 1 | 3.799 | 56.661 | 3.799 |
| All origins in first 30 s starting at recovery | 30 | 4.262 | 10.560 | 4.262 |
| Complete R5 mismatch subset | 693 | 30.615 | 7.179 | 7.103 |

Forecasts spanning recovery account for 4.3% of the mismatch origins and 32.6% of ASPF’s summed absolute error. ASPF and residual HGB differ only at the recovery-second origin within this subset; the direct branch is selected there. The overall evaluation retains all eligible forecasts spanning and following recovery. RSRP and PCI change at recovery.

### Computational timing

The historical CPU timing used 120 cached R4 origins sampled without replacement, with the first six used for warm-up and included in the timed sample. The residual path includes centering, inference and reconstruction; the direct path uses a precomputed feature vector. The dual-path timing executes both predictors sequentially. It excludes online PCI selection, motion estimation, map queries and acquisition. Mean residual-path latency is 2.129 ms; dual-path mean and P95 are 3.085 and 3.670 ms. The six serialized regression heads and associated stored statistics/configuration occupy 2,488,470 bytes (2.49 MB).
