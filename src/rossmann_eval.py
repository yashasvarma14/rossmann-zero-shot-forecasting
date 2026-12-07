"""
rossmann_eval.py
shared helpers for our rossmann project. everyone imports this so we all use
the same splits, the same clean data and the same scoring. if you think
something in here is wrong, tell the group before changing it, otherwise
our numbers stop being comparable.

how to use it in your own notebook:
    import sys
    sys.path.append("/content/drive/MyDrive/rossmann_project/src")
    import rossmann_eval as rv
    rv.setup("/content/drive/MyDrive/rossmann_project")
"""
import os
import json
import time
import numpy as np
import pandas as pd

PROJECT_DIR = None
PROTOCOL = None
_CACHE = {}

# columns that are only known AFTER the day happens. never feed these into a forecast
LEAKY_COLS = ["Sales", "Customers", "open_zero"]

# known-in-advance stuff we hand to the foundation models
FM_COVARIATES = ["open", "promo", "state_holiday", "school_holiday", "promo2_month"]

# store.csv spells september as "Sept" so a normal month lookup doesn't work
MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
              7: "Jul", 8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}


# ---------------------------------------------------------------- setup

def setup(project_dir):
    """point the module at our shared drive folder and load the protocol"""
    global PROJECT_DIR, PROTOCOL
    PROJECT_DIR = project_dir
    with open(_path("data", "clean", "protocol.json")) as f:
        PROTOCOL = json.load(f)
    _CACHE.clear()
    return PROTOCOL


def _path(*parts):
    assert PROJECT_DIR is not None, "run rv.setup(PROJECT_DIR) first"
    return os.path.join(PROJECT_DIR, *parts)


def fold_dates(fold):
    f = PROTOCOL["folds"][fold]
    return pd.Timestamp(f["start"]), pd.Timestamp(f["end"])


def load_clean():
    if "clean" not in _CACHE:
        _CACHE["clean"] = pd.read_parquet(_path("data", "clean", "rossmann_clean.parquet"))
    return _CACHE["clean"]


def load_fm_panel():
    if "fm" not in _CACHE:
        _CACHE["fm"] = pd.read_parquet(_path("data", "clean", "fm_panel.parquet"))
    return _CACHE["fm"]


# ---------------------------------------------------------------- cleaning (also reused for kaggle test.csv)

def clean_store_table(store_raw):
    """fixes the missing competitor / promo2 fields in store.csv"""
    s = store_raw.copy()

    # 3 stores have no competitor distance. treating that as "no competitor close by"
    s["comp_distance_missing"] = s["CompetitionDistance"].isna().astype(int)
    s["CompetitionDistance"] = s["CompetitionDistance"].fillna(100_000)  # bigger than the max (~76k)

    # a lot of stores don't say when the competitor opened. we flag it and
    # assume the competitor was already there before our data starts
    s["comp_since_unknown"] = s["CompetitionOpenSinceYear"].isna().astype(int)
    yr = s["CompetitionOpenSinceYear"].fillna(1900).astype(int).astype(str)
    mo = s["CompetitionOpenSinceMonth"].fillna(1).astype(int).astype(str).str.zfill(2)
    s["comp_open_date"] = pd.to_datetime(yr + "-" + mo + "-01")

    # promo2 start = monday of the iso week they give us
    # (the 544 NaNs here are just stores that never joined promo2, not real missing data)
    wk = s["Promo2SinceWeek"].fillna(1).astype(int).astype(str).str.zfill(2)
    yr2 = s["Promo2SinceYear"].fillna(1900).astype(int).astype(str)
    start = pd.to_datetime(yr2 + "-W" + wk + "-1", format="%G-W%V-%u")
    s["promo2_start"] = start.where(s["Promo2"] == 1)
    s["PromoInterval"] = s["PromoInterval"].fillna("")
    return s


def add_features(df, store_clean):
    """merges store info onto daily rows + builds the calendar / promo2 / competitor columns"""
    out = df.merge(store_clean, on="Store", how="left")
    d = out["Date"]

    out["DayOfWeek"] = d.dt.dayofweek + 1  # recompute so the filled-in gap rows are right too
    out["year"] = d.dt.year
    out["month"] = d.dt.month
    out["day"] = d.dt.day
    out["week_of_year"] = d.dt.isocalendar().week.astype(int).values

    out["state_holiday_any"] = (out["StateHoliday"] != "0").astype(int)
    out["any_holiday"] = ((out["state_holiday_any"] == 1) | (out["SchoolHoliday"] == 1)).astype(int)

    # competitor: is it open yet, and for how many months
    known = out["comp_since_unknown"] == 0
    out["comp_open"] = np.where(known, (d >= out["comp_open_date"]).astype(int), 1)
    months = (d.dt.year - out["comp_open_date"].dt.year) * 12 + (d.dt.month - out["comp_open_date"].dt.month)
    out["comp_months_open"] = months.clip(lower=0).where(known)  # NaN when we don't know

    # promo2: store has joined, and this month is one of its restart months
    out["promo2_active"] = ((out["Promo2"] == 1) & (d >= out["promo2_start"])).astype(int)
    month_name = d.dt.month.map(MONTH_ABBR)
    in_interval = np.array([m in pi.split(",") for m, pi in zip(month_name, out["PromoInterval"])])
    out["promo2_month"] = ((out["promo2_active"] == 1) & in_interval).astype(int)
    return out


# ---------------------------------------------------------------- splits

def get_split(fold, df=None):
    """
    history = every row before the window starts (has Sales)
    future  = the 42 days we forecast, with Sales and the other leaky columns removed
    """
    df = load_clean() if df is None else df
    start, end = fold_dates(fold)
    hist = df[df["Date"] < start].copy()
    fut = df[(df["Date"] >= start) & (df["Date"] <= end)]
    fut = fut.drop(columns=[c for c in LEAKY_COLS if c in fut.columns]).copy()
    return hist, fut


def make_fm_inputs(fold, max_context_days=None, panel=None):
    """
    long format for chronos-2 / timesfm / moirai: one series per store.
    context = unique_id, ds, y + covariates up to the day before the window
    future  = unique_id, ds + covariates for the 42 forecast days (no y obviously)
    max_context_days lets us cut history short (cold start experiment later)
    """
    panel = load_fm_panel() if panel is None else panel
    start, end = fold_dates(fold)
    ctx = panel[panel["ds"] < start]
    if max_context_days is not None:
        ctx = ctx[ctx["ds"] >= start - pd.Timedelta(days=max_context_days)]
    fut = panel[(panel["ds"] >= start) & (panel["ds"] <= end)].drop(columns=["y"])
    return ctx.reset_index(drop=True), fut.reset_index(drop=True)


def fill_gaps(ctx):
    """
    ONLY use this if your model crashes on NaN. fills the 2014 gap with the
    store's median for that weekday (from the context only, so no leakage).
    if you use it, say so in your notes when you save predictions
    """
    ctx = ctx.copy()
    dow = ctx["ds"].dt.dayofweek
    med = ctx.groupby([ctx["unique_id"], dow])["y"].transform("median")
    ctx["y_was_filled"] = ctx["y"].isna().astype(int)
    ctx["y"] = ctx["y"].fillna(med)
    return ctx


def from_fm(df, pred_col, id_col="unique_id", time_col="ds"):
    """turns a foundation model output back into Store / Date / Sales_pred"""
    return pd.DataFrame({
        "Store": df[id_col].astype(int).values,
        "Date": pd.to_datetime(df[time_col]).values,
        "Sales_pred": df[pred_col].astype(float).values,
    })


# ---------------------------------------------------------------- metrics

def rmspe(y, yhat):
    """kaggle's metric. rows with y = 0 are ignored"""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    m = y > 0
    return float(np.sqrt(np.mean(((y[m] - yhat[m]) / y[m]) ** 2)))


def mae(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    m = y > 0
    return float(np.mean(np.abs(y[m] - yhat[m])))


# ---------------------------------------------------------------- saving predictions

def _expected_keys(fold):
    start, end = fold_dates(fold)
    df = load_clean()
    return df.loc[(df["Date"] >= start) & (df["Date"] <= end), ["Store", "Date"]]


def save_predictions(pred, model, fold, runtime_sec=None, notes=""):
    """
    every model saves through this so the scorer can find it.
    pred needs Store, Date, Sales_pred for ALL 1115 stores x 42 days (closed days too, they just don't get scored)
    """
    assert "__" not in model, "please no double underscores in the model name"
    assert fold in PROTOCOL["folds"], f"unknown fold {fold}"
    for c in ["Store", "Date", "Sales_pred"]:
        assert c in pred.columns, f"missing column {c}"

    p = pred[["Store", "Date", "Sales_pred"]].copy()
    p["Store"] = p["Store"].astype(int)
    p["Date"] = pd.to_datetime(p["Date"])
    p["Sales_pred"] = p["Sales_pred"].astype(float)

    assert not p.duplicated(["Store", "Date"]).any(), "duplicate Store/Date rows"
    assert np.isfinite(p["Sales_pred"]).all(), "NaN or inf in predictions"
    exp = _expected_keys(fold)
    merged = exp.merge(p, on=["Store", "Date"], how="left", indicator=True)
    n_missing = (merged["_merge"] == "left_only").sum()
    assert n_missing == 0, f"{n_missing} store-days missing from your predictions"
    assert len(p) == len(exp), f"got {len(p)} rows, expected {len(exp)} (extra dates?)"

    if (p["Sales_pred"] < 0).any():
        print(f"heads up: {(p['Sales_pred'] < 0).sum()} negative predictions clipped to 0")
        p["Sales_pred"] = p["Sales_pred"].clip(lower=0)

    os.makedirs(_path("predictions"), exist_ok=True)
    p.to_parquet(_path("predictions", f"{model}__{fold}.parquet"), index=False)

    # run log = our compute comparison table for the write-up
    log_path = _path("predictions", "run_log.csv")
    row = pd.DataFrame([{"model": model, "fold": fold, "runtime_sec": runtime_sec,
                         "saved_at": time.strftime("%Y-%m-%d %H:%M"), "notes": notes}])
    row.to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
    return p


def load_predictions(model, fold):
    return pd.read_parquet(_path("predictions", f"{model}__{fold}.parquet"))


# ---------------------------------------------------------------- scoring

SEGMENTS = {
    "store_type": "StoreType",
    "assortment": "Assortment",
    "promo_day": "Promo",
    "holiday": "any_holiday",
    "gap_store": "gap_store",
    "horizon_week": "horizon_week",
    "day_of_week": "DayOfWeek",
}


def _scored_frame(pred, fold):
    start, end = fold_dates(fold)
    act = load_clean()
    act = act[(act["Date"] >= start) & (act["Date"] <= end)]
    m = act.merge(pred[["Store", "Date", "Sales_pred"]], on=["Store", "Date"], how="left")
    m = m[m["Sales"] > 0].copy()  # same rule as kaggle: zero-sales days don't count
    m["horizon_week"] = (m["Date"] - start).dt.days // 7 + 1
    return m


def score(pred, fold):
    m = _scored_frame(pred, fold)
    promo = m[m["Promo"] == 1]
    return {"rmspe": rmspe(m["Sales"], m["Sales_pred"]),
            "mae": mae(m["Sales"], m["Sales_pred"]),
            "rmspe_promo": rmspe(promo["Sales"], promo["Sales_pred"]),
            "n_scored": len(m)}


def score_by_segment(pred, fold):
    m = _scored_frame(pred, fold)
    rows = []
    for seg, col in SEGMENTS.items():
        for level, g in m.groupby(col):
            rows.append({"segment": seg, "level": level, "n": len(g),
                         "rmspe": rmspe(g["Sales"], g["Sales_pred"]),
                         "mae": mae(g["Sales"], g["Sales_pred"])})
    return pd.DataFrame(rows)


def results_table(include_test=False):
    """
    the master table. by default only shows validation folds so nobody
    ends up picking models / weights by peeking at the test window
    """
    files = [f for f in os.listdir(_path("predictions")) if f.endswith(".parquet")]
    rows = []
    for f in files:
        model, fold = f[:-8].split("__")
        if fold == "test" and not include_test:
            continue
        s = score(pd.read_parquet(_path("predictions", f)), fold)
        rows.append({"model": model, "fold": fold, **s})
    if not rows:
        return pd.DataFrame()
    long = pd.DataFrame(rows)

    val = long[long["fold"].str.startswith("val")]
    table = val.pivot(index="model", columns="fold", values="rmspe").add_prefix("rmspe_")
    agg = val.groupby("model")[["rmspe", "mae", "rmspe_promo"]].mean()
    table["rmspe_val_mean"] = agg["rmspe"]
    table["mae_val_mean"] = agg["mae"]
    table["rmspe_promo_val_mean"] = agg["rmspe_promo"]
    if include_test:
        t = long[long["fold"] == "test"].set_index("model")
        table["rmspe_test"] = t["rmspe"]
        table["mae_test"] = t["mae"]
        table["rmspe_promo_test"] = t["rmspe_promo"]
    return table.sort_values("rmspe_val_mean").round(4)
