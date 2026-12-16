# Experiment protocol

## Experimental configuration

The pipeline applies K-Means, LightGBM and TreeSHAP to the white-wine data. The journal configuration uses the empirical quality-category frequency as a surrogate feature; the eleven-feature configuration excludes it.

## Reproduction reference

The reference cluster counts are [1126, 1796, 1976] in cluster-ID order. The reference contains 4,898 row-level cluster labels. Using scikit-learn 1.8.0, raw predictors, seed 1023 and one initialization reproduces every label in the same order.

Row fingerprint: SHA-256 of the twelve ordered source columns, multiplied by 1e6, rounded, converted to little-endian int64, and serialized in row order:
`53af8cd68cb4eb36ad3275f06fa2bb34b550d4001c26de851664158e3dcce1bf`.

Saved label fingerprint: SHA-256 of 4,898 unsigned bytes in source order:
`a27a91ce1626076f592e47e28695d8d70f6cc4df116408d5eb354fc35ff428e7`.

## Implementation choices

The final raw-feature K-Means fit is kept distinct from the standardized candidate sweep; two-dimensional PCA is for visualization. Explicit n_init=1 matches the journal assignments. CPU threads are configurable. Dependencies pin a modern Python environment. Portable PNG/PDF figures are generated, with cluster assignments and feature rankings exported for further analysis. SHAP's old list-of-arrays and modern multiclass array formats are normalized to (rows, features, classes). The global ranking sums per-class mean absolute SHAP values; it is not a signed allocation for the silhouette game. Class-specific explanations condition on the output class and use all observations in the journal configuration.

Both surrogate modes are trained on the same fitted partition; their agreement is in-sample. The eleven-feature mode tests removal of the quality-derived predictor without changing clustering. It does not replace a separate held-out or exact silhouette-game study. The label fingerprint verifies the original clustering result, not bitwise identity of the original LightGBM model or SHAP values.
