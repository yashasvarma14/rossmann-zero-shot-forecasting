# Can 2026's Forecasting AI Beat a 2015 Kaggle Winner? (Rossmann Store Sales)

## Finding

**No, but it gets close, and with no training at all.** We rebuilt the 2015 Kaggle-winning approach (gradient-boosted trees with hand-built features) using LightGBM, and it scored **0.106 RMSPE** on a six-week test window. The best 2026 foundation model, Google's **TimesFM-3**, scored **0.125** without ever being trained on Rossmann data.

Most of that gap came down to one input. Given only past sales, the foundation models lost to a simple 13-week median (0.154 vs 0.138). Once we also gave them the promo and holiday calendar, which Rossmann plans ahead of time, their error dropped by **17–24%**. Correcting their output afterward, blending them with LightGBM and stacking them didn't close the rest of the gap.

![Test RMSPE for every model](figures/test_scoreboard.png)

| Model | Test RMSPE | Test MAE (€ per store-day) |
|---|---|---|
| **LightGBM (2015 approach)** | **0.106** | **526** |
| LightGBM + Chronos-2 blend | 0.109 | 528 |
| Residual stacking | 0.124 | 629 |
| TimesFM-3 + calendar | 0.125 | 623 |
| Chronos-2 + calendar | 0.128 | 665 |
| Weekday × promo median | 0.138 | 688 |
| Chronos-2, sales only | 0.154 | 761 |
| TimesFM-3, sales only | 0.165 | 885 |
| TimesFM-2.5, sales only | 0.207 | 1,105 |
| Moirai 2.0, sales only | 0.217 | 1,107 |
| ETS | 0.238 | 1,248 |
| Seasonal naive | 0.349 | 1,485 |

**Recommendation:** use LightGBM where accuracy matters most. If you use a foundation model, always give it the promo, holiday and closure calendar. With it, the model gets within about 2 points of LightGBM in under a minute per forecast and needs no data science team.

## Why this project

In 2015, Rossmann (3,000+ drugstores across Europe) put daily sales forecasting on Kaggle. Store managers were forecasting six weeks ahead by hand to plan staff and stock. The winners used XGBoost and a lot of feature engineering.

Ten years later, Amazon, Google and Salesforce offer time-series **foundation models**: large neural networks pretrained on huge collections of time series from many industries. They claim to forecast any series **zero-shot**, meaning you hand them a store's history and they forecast it with no training on your data. Their weights never change.

We wanted to test that claim on a problem where we know what good looks like: **can a model that has never seen Rossmann beat one built specifically for it?** This was our final project for our machine learning / deep learning class in the McCombs MSBA program at UT Austin.

## Data

[Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales/data) on Kaggle (not committed, see [`data/README.md`](data/README.md)). The two files the analysis uses:

- `train.csv`: 1,017,209 rows, one per store per day, Jan 1, 2013 to Jul 31, 2015. The target is `Sales` in euros.
- `store.csv`: one row per store (1,115 stores), covering type, assortment, competition and recurring promotions.

Three patterns drive sales, and all three are known in advance:

- **Promotions:** promo days average €8,228 vs €5,929 without (+39%).
- **Sundays:** most stores are closed by law; only 33 of 1,115 ever open.
- **December:** about €8,600 a day vs €6,500–7,200 in other months.

![Weekly sales with validation and test windows](figures/weekly_sales_windows.png)

## Method

**Cleaning.** We filled in a full calendar for every store (1,050,330 rows), kept closed days as 0, and left the 2014 gap blank for the 180 stores missing six months of data. We flagged 54 "open but zero sales" days and kept them out of scoring. We dropped `Customers`, since it's only known after the day ends. We also fixed `store.csv` spelling September as "Sept", which silently breaks a normal month lookup.

**Fair test.** Every model forecasts all 42 days of a window at once, using only data from before it:

| Window | Dates (2015) | Used for |
|---|---|---|
| Validation 1–3 | Feb 14 – Jun 19 | tuning and design decisions |
| Test | Jun 20 – Jul 31 | scored once, at the end |

The metric is RMSPE (Kaggle's), scored on open days with sales.

**Models.**

1. **Baselines:** seasonal naive, 13-week weekday × promo median, ETS.
2. **The 2015 approach:** LightGBM on log sales with 36 hand-built features (calendar, days since/until promos and holidays, store details, store history). Early stopping on validation 1 picked 2,306 trees.
3. **Zero-shot foundation models:** Chronos-2 (Amazon), TimesFM-3 and TimesFM-2.5 (Google), Moirai 2.0 (Salesforce). None of them were trained on Rossmann.
4. **A "ladder" of help for each foundation model:** sales only → + calendar → + post-processing. A LoRA fine-tune of Chronos-2 failed on a library version conflict.
5. **Hybrids:** a weighted LightGBM + Chronos-2 blend, and residual stacking, where a small LightGBM learns Chronos-2's mistakes.

![How zero-shot works](figures/zero_shot_diagram.png)

## Results

**The calendar was the big fix.** It cut Chronos-2's error from 0.154 to 0.128 and TimesFM-3's from 0.165 to 0.125. Post-processing helped the models that couldn't see the calendar (Moirai: 0.217 → 0.162) but hurt the ones that could, because it counted the promo effect twice.

![Foundation model ladder](figures/foundation_model_ladder.png)

**LightGBM wins on retail knowledge.** Its most important feature is each store's usual sales for that weekday. "Days since the promo started," a hand-built feature, matters more than the plain promo flag.

![LightGBM top features](figures/lightgbm_top_features.png)

**Blending didn't help.** On validation, the best blend weight was 100% LightGBM. The residual model's biggest corrections came from "days until a holiday" and "days until a closure," which shows what the foundation models still miss.

**Speed.** Per 42-day forecast on a Colab T4, LightGBM took 274 s (plus training and feature work), TimesFM-3 52 s, Chronos-2 35 s and Moirai 2 s.

**Limitations:** 2013–2015 data from one retailer, a single test window, and possible pretraining contamination, since Rossmann is a well-known public dataset.

The full write-up is in [`report/Rossmann_Blog.pdf`](report/Rossmann_Blog.pdf).

## How to run

**Just want to see the results?** The notebook on GitHub is saved with all its outputs (tables, charts and scores from our final run), so you can read it without running anything.

To run it yourself, use **Google Colab with a T4 GPU**. A full run takes about an hour.

1. Download the full dataset from the [Kaggle competition page](https://www.kaggle.com/c/rossmann-store-sales/data): all four CSVs (`train.csv`, `store.csv`, `test.csv`, `sample_submission.csv`) or the zip.
2. Open [`notebooks/rossmann_full_pipeline.ipynb`](notebooks/rossmann_full_pipeline.ipynb) in Colab, set the runtime to T4, and run all cells. Allow access when it asks to mount your Google Drive.
3. When a **Choose Files** button appears, select the four CSVs or the zip. They're saved to `MyDrive/rossmann_project/data/raw/`, so you only upload once. On later runs the notebook finds them there and skips the upload.
4. The notebook installs the forecasting libraries, writes the shared module `src/rossmann_eval.py` into `MyDrive/rossmann_project/src/`, and runs Parts 1–5 in order. Predictions, clean data and figures are saved in the same Drive folder.

To work locally instead: `pip install -r requirements.txt`. Moirai's install steps are in the comments there.

## Repo layout

```
notebooks/   rossmann_full_pipeline.ipynb, the full pipeline (Parts 1–5), saved with outputs
src/         rossmann_eval.py, shared splits, data loading and scoring
results/     test_results.csv, final test scores for every model
figures/     charts used in this README and the report
report/      the project write-up (blog post) as PDF and Word
data/        where to get the Kaggle data (not committed)
requirements.txt
```

## Team

Yashas Varma, Dipti Patil, Arjun Rajesh, Shirley Chen, Dhilan Vivek · McCombs MSBA, UT Austin, Fall 2026
