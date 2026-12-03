# Optional model cores

Use the pinned revisions in THIRD_PARTY_NOTICES.md. The core ASPF and synthetic example have no dependency on the modules below. For an optional comparison, add an authorized local checkout or local compatibility module to your Python module path. Install its dependencies according to the upstream project. This repository does not mirror the upstream trees.

| Model | Interface consumed locally |
|---|---|
| Proceed | Add the OnlineTSF root and its dependencies. The adapter imports `adapter.proceed.Proceed`, whose constructor accepts a dense backbone and arguments. |
| OLinear | Expose `Model` from the historical OLinear core as `OLinearCore`. The adapter supplies fit-only basis arrays, and expects the original `fc` interface for representation fusion. Resolve upstream `layers.RevIN` and encoder dependencies from the same checkout. |
| XLinear | Expose the original `Model` via `XLinear`. The fusion mode uses the native prediction head input. |
| CrossLinear | Expose the original `Model` via `CrossLinear`. The archived benchmark uses late fusion and calls its native forecast method. |
| TimeXer | Expose `models.TimeXer.Model` as `TimeXerCore.model.Model` with the original layers available. |
| DAG | Add the benchmark package root. Import the original `ts_benchmark.baselines.dag.models.dag_model.DAGModel`. |

TiDE is a compact implementation in `aspf.temporal`. Before a paper experiment, verify that the applicable interface loads and that the exact external source revision is available. The repository does not automate downloading or installing these project-specific interfaces.
