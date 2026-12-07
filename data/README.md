# data

The raw files aren't committed. Download all four CSVs (or the zip) from the [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales/data) competition on Kaggle:

```
train.csv
store.csv
test.csv
sample_submission.csv
```

You don't need to put them in this folder. The notebook runs in Colab and keeps its data in Google Drive:

1. Run the notebook in Colab. When a **Choose Files** button appears, select the four CSVs or the zip.
2. They're saved to `MyDrive/rossmann_project/data/raw/`, so you only upload once.
3. The notebook then writes the cleaned files (`rossmann_clean.parquet`, `fm_panel.parquet`, `fm_static.parquet`, `protocol.json`) to `MyDrive/rossmann_project/data/clean/`.

All models are trained and scored on `train.csv` and `store.csv`. The notebook also loads and cleans Kaggle's `test.csv`, so it has to be there. `sample_submission.csv` isn't used, but it comes in the same zip.
