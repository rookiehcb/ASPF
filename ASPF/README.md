# ASPF

Code accompanying the manuscript **Level-Offset Decoupling for Radio Map-Assisted Multi-Horizon RSRP Forecasting in Urban Rail Communications**.

ASPF combines position-conditioned radio map features with direct and offset-centered residual HGB predictors. The residual branch subtracts the recent median map residual from both historical radio channels. It reconstructs future RSRP from the projected map endpoint, that offset and the learned residual. The reference PCI set selects the branch.

## Installation and example

Install from this checkout:

```sh
python -m pip install .
aspf synthetic --output observations.csv --config run.json
aspf train --data observations.csv --config run.json --model example.joblib
aspf predict --data observations.csv --model example.joblib --run example-5 --output forecast.csv
aspf evaluate --data observations.csv --model example.joblib --run example-5 --output metrics.csv
aspf paper-evaluation --data observations.csv --config run.json --output outer-metrics.csv
```

The example files are generated from an analytic corridor and seeded noise. Use only model files you generated yourself. See [data format](docs/DATA_FORMAT.md), [experiment entry points](docs/PAPER_EXPERIMENTS.md), and [reproducibility](docs/REPRODUCIBILITY.md). Install the neural extra and prepare the relevant external core for optional neural comparisons.

## Data availability

The original railway measurement data are not included in this repository due to data-sharing restrictions. The repository provides the implementation and experimental configurations of the proposed method and associated evaluation procedures. The synthetic example enables demonstration and software testing. Reproducing the reported numerical results requires authorized measurements and the associated evaluation inputs.

## Citation and licensing

Use the full manuscript title above. The authors will provide formal author, venue and DOI metadata when available. Release licensing is pending author confirmation. External code retains its upstream terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).
