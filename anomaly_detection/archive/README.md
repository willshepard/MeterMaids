# Archived models (IF1, IF2)

Earlier anomaly detection models, replaced by IF3 (`../if_model_3.py`). `evaluate.py` can still score
them (`DETECTOR = "IF1"` or `"IF2"`) for comparison.

| File | What it is |
|---|---|
| `if_baseline.py` | **IF1**, the original model: two Isolation Forests (6-hour window shape and daily summary). Combines the three notebooks below into one file. Run `python if_baseline.py` to write the clean meter list (`data/combined_accepted.parquet`) that `inject.py` needs. |
| `if_model_2.py` | **IF2**, the second model. |
| `if_combined_pipeline.ipynb` | The IF1 notebook, with plots and diagnostics (score distributions, contamination sweep, example meters). Writes the same clean meter list as `if_baseline.py`. |
| `windows_if.ipynb`, `summaries_if.ipynb` | Early notebooks for each of IF1's two forests on its own (exploratory; they clip negative readings and use `log1p` features, unlike the final IF1). |

All three notebooks read `data/final_trimmed.parquet` at the top of the repository. Run them from this folder.
