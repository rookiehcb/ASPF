# Reproducibility

The public implementation covers method reuse on aligned user-supplied data. Numerical matching of the paper is conditional on authorized dataset, coordinate conversion, original timestamp and issue masks, and appropriate historical environments. The synthetic output is a software check.

Direct and centered heads are selected separately. The direct branch follows its original pooled reference validation and endpoint scaling. The residual branch uses fit-only residual normalization, run-balanced selection and scaled segment statistics. Extended Table II, fixed mechanism controls and independently selected S2 comparisons remain separate.

Historical benchmark environments differ from the release smoke-test environment. Core smoke tests used Python 3.12.7, scikit-learn 1.5.1, NumPy 1.26.4, SciPy 1.13.1 and pandas 2.2.2. Optional interfaces were checked with PyTorch 2.8.0+cu129 on CPU. The historical neural baseline environment used Python 3.9.23 and scikit-learn 1.6.1. See THIRD_PARTY_NOTICES.md for the external model cores and source provenance.

