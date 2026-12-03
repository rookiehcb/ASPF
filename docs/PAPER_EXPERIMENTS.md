# Experiment entry points

- Core model and physics baselines: `aspf paper-evaluation` uses two references for a held-out core run and three core references for every external run. It keeps the guarded fitting/validation split within each reference run.
- Position baselines: `aspf.motion.forecast` exposes CV-displacement, CA and IMM projections. Estimate process-noise settings using reference runs.
- F3 neural models: `aspf.advanced.fit_f3_neural` consumes the fit/validation/test feature dictionaries used by `aspf.models.fit_branch`. Optional external cores supply the architecture. The fit-only OLinear basis is calculated at run time.
- Native S2: `aspf.advanced.native_s2` uses the 12 HGB and 16 DAG candidates in `configs/native_s2.json`. Supply a single fixed config for paired inputs or the full pool for independent validation selection. Variants H0/D0 are direct, H1/D1 uncentered residual, H2/D2 offset-centered residual. Append _noMap to remove future map and corresponding mask from the learner while keeping residual reconstruction. A DAG configuration with beta=0 disables auxiliary loss. Combine absolute and reconstructed predictions using `aspf.models.select`.
- Residual TiDE and Proceed: `aspf.temporal.compare` accepts a fit/validation/test dictionary for one held-out run. Supply accurate issue and complete-target arrival indices for Proceed where target matching departs from the nominal one-second grid. The archive's original checks require test masks and matched target availability.
- Report metrics from signed per-window errors with `aspf.evaluation.equal_run_seed`, then use `paired_block_interval` for the descriptive matched contrasts. Use the 60 s blocks required for the fixed S2 mechanism comparison.


For the benchmark CLI, run `python -m aspf.suite --help`. A synthetic example is:

```sh
python -m aspf.suite --data observations.csv --settings run.json --held example-5 --method extended --output extended.csv
```

Use the same entry point with `--method tide`, `proceed`, or the neural method name, and meet the applicable requirements in [Optional model cores](EXTERNAL_CORES.md). For fixed native S2 controls, extract a one-element candidate list from the applicable fold in `configs/native_s2.json`. For a fixed MLP mechanism contrast, use a fold entry in `configs/mlp_f3_fixed.json` as the model-config JSON. The core CLI for a user dataset starts at harmonized observations; use an authorized import/matching layer for exact historical support.

## Search accounting and matched evaluation

The F3 MLP, OLinear, XLinear and TimeXer searches use 14 base hyperparameter configurations with the L adapter. The two best L configurations each receive two additional fusion trials (N and F), for up to 18 validation-scored configuration/adapter combinations before seed confirmation. CrossLinear uses eight configurations with its L adapter. The HGB and native S2 pools are separate. This documents the existing search; it does not change it.

Core evaluation uses a common finite issue mask across compared methods, and the benchmark CLI uses a common mask across the seeds of each selected method. A nonempty intersection is required; exclusions raise a warning. Compare independently invoked external methods only after matching their issue keys, or verify that no exclusions occurred and the original input keys agree.

Proceed accepts an optional arrival index on the same one-second grid as issue indices. Complete-target feedback may not be released before issue + 30 s; it may be later if observations are delayed. The caller must supply the actual availability indices when they differ from the nominal grid.
