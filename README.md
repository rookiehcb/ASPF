# ASPF

Code accompanying the manuscript **Level-Offset Decoupling for Radio Map-Assisted Multi-Horizon RSRP Forecasting in Urban Rail Communications**.

ASPF combines position-conditioned radio map features with direct and offset-centered residual HGB predictors. The residual branch subtracts the recent median map residual from both historical radio channels. It reconstructs future RSRP from the projected map endpoint, that offset and the learned residual. The reference PCI set selects the branch.

## Installation and example

Clone or download the repository, then run the following commands from its root (the directory containing `pyproject.toml`). Use a dedicated virtual environment. See [environment notes](docs/REPRODUCIBILITY.md) for the historical and smoke-test environments.

```sh
python -m pip install .
aspf synthetic --output observations.csv --config run.json
aspf train --data observations.csv --config run.json --model example.joblib
aspf predict --data observations.csv --model example.joblib --run example-5 --output forecast.csv
aspf evaluate --data observations.csv --model example.joblib --run example-5 --output metrics.csv
aspf paper-evaluation --data observations.csv --config run.json --output outer-metrics.csv
```

The example files are generated from an analytic corridor and seeded noise. Use only model files you generated yourself. See [data format](docs/DATA_FORMAT.md), [experiment entry points](docs/PAPER_EXPERIMENTS.md), and [reproducibility](docs/REPRODUCIBILITY.md). Install the neural extra and prepare the relevant external core for optional neural comparisons.

## Tests

```sh
python -m pip install '.[test]'
python -m pytest -q
```

The core tests use synthetic inputs only. The optional neural comparisons require the `neural` extra and, where applicable, the external cores described in [EXTERNAL_CORES.md](docs/EXTERNAL_CORES.md).

## Data availability

The original railway measurement data are not included in this repository due to data-sharing restrictions. The repository provides the implementation and experimental configurations of the proposed method and associated evaluation procedures. The synthetic example enables demonstration and software testing. Reproducing the reported numerical results requires authorized measurements and the associated evaluation inputs.

See [Experiment protocol and additional results](docs/EXPERIMENT_PROTOCOL_AND_RESULTS.md) for the evaluation protocol, model settings, and supporting results.

## Citation and licensing

Use the full manuscript title above and identify the exact tag or commit used. The initial published code snapshot is [V1.0.0](https://github.com/rookiehcb/ASPF/releases/tag/V1.0.0). See [CHANGELOG.md](CHANGELOG.md) for subsequent changes. Formal author, venue and DOI metadata are pending confirmation.

The original ASPF code and associated software documentation are released under the [MIT License](LICENSE). Third-party implementations and dependencies remain subject to their respective licenses; see [Third-party notices](THIRD_PARTY_NOTICES.md). The license does not grant access to or redistribution rights for the restricted railway measurement data.
