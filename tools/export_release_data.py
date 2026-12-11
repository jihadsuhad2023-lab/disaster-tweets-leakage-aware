"""Export the shareable release files (no tweet text) from the notebook outputs.

Run once from the repository root after NB1-NB4 have finished:

    python tools/export_release_data.py

It reads outputs/nb1_outputs, outputs/nb2_outputs, outputs/nb3_outputs and outputs/nb4_outputs
and writes CSV files to data/release/. Tweet text is never written: only Kaggle tweet IDs,
labels, group and fold assignments, audit judgements and model scores. Other folders can be
given with --nb1 / --nb2 / --nb3 / --nb4 / --out.
"""
import argparse, glob, os, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--nb1", default="outputs/nb1_outputs")
ap.add_argument("--nb2", default="outputs/nb2_outputs")
ap.add_argument("--nb3", default="outputs/nb3_outputs")
ap.add_argument("--nb4", default="outputs/nb4_outputs")
ap.add_argument("--out", default="data/release")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
TEXT_COLS = {"text", "text_clean", "text_norm", "tweet", "location"}


def save(df, name):
    bad = TEXT_COLS & set(map(str, df.columns))
    assert not bad, f"refusing to write text columns {bad} to {name}"
    path = os.path.join(a.out, name)
    df.to_csv(path, index=False, compression="gzip" if name.endswith(".gz") else None)
    print(f"{name:40s} {len(df):>8,d} rows")


# ---- 1. Kaggle training tweets: IDs, original and resolved labels, duplicate groups ----
raw = pd.read_parquet(os.path.join(a.nb1, "kaggle_raw.parquet"))
dedup = pd.read_parquet(os.path.join(a.nb1, "kaggle_dedup.parquet"))
keep = [c for c in ["id", "uid", "target", "resolved_target", "exact_group", "exact_group_size",
                    "dedup_uid", "in_common_subset", "keyword_rederived"] if c in raw.columns]
save(raw[keep].rename(columns={"uid": "raw_uid", "target": "target_original"}), "kaggle_train_labels_and_groups.csv")

dcols = [c for c in ["uid", "id", "target", "n_merged", "label_was_conflicting",
                     "nd_group_70", "nd_group_80", "nd_group_90"] if c in dedup.columns]
save(dedup[dcols].rename(columns={"uid": "dedup_uid", "id": "representative_id", "target": "target_resolved"}),
     "kaggle_dedup_groups.csv")

# ---- 2. Fold assignments for the three protocols ----
for p in ("P1", "P2", "P3"):
    f = os.path.join(a.nb1, f"folds_{p}.parquet")
    if os.path.exists(f):
        save(pd.read_parquet(f).drop(columns=[c for c in TEXT_COLS], errors="ignore"), f"folds_{p}.csv")

# ---- 3. Audit sample: annotator judgements, gold labels and error categories ----
tab = glob.glob(os.path.join(a.nb4, "tables", "nb4_tables.xlsx")) + glob.glob(os.path.join(a.nb4, "nb4_tables.xlsx"))
if tab:
    aud = pd.read_excel(tab[0], sheet_name="audit_annotations")
    aud = aud.drop(columns=[c for c in aud.columns if str(c).startswith("Unnamed")])
    rep = dedup.set_index("uid")["id"]
    aud.insert(2, "representative_id", aud["uid"].map(rep).values)
    cat_f = os.path.join(a.nb4, "audit", "audit_error_categories.xlsx")
    if os.path.exists(cat_f):
        cat = pd.read_excel(cat_f)
        cat.columns = [str(c).strip().lower() for c in cat.columns]
        if {"item", "category"} <= set(cat.columns):
            aud = aud.merge(cat[["item", "category"]], on="item", how="left")
    save(aud.rename(columns={"uid": "dedup_uid"}), "audit_sample_300.csv")
else:
    print("nb4_tables.xlsx not found: audit file skipped")

# ---- 4. Out-of-fold scores of every model (logits, before calibration) ----
rows = []
for f in sorted(glob.glob(os.path.join(a.nb2, "oof", "*.npz")) + glob.glob(os.path.join(a.nb3, "*__P3__r*__k*.npz"))):
    m = re.match(r"(.+)__(P[123])__r(\d)__k(\d)\.npz$", os.path.basename(f))
    if not m:
        continue
    z = np.load(f, allow_pickle=True)
    rows.append(pd.DataFrame({"model": m.group(1), "protocol": m.group(2), "rep": int(m.group(3)), "fold": int(m.group(4)),
                              "uid": z["uid"], "y": z["y"], "logit": np.round(z["logit"].astype(float), 5)}))
for f in sorted(glob.glob(os.path.join(a.nb3, "zs_*__kaggle.npz"))):
    z = np.load(f, allow_pickle=True)
    rows.append(pd.DataFrame({"model": os.path.basename(f)[:-len("__kaggle.npz")], "protocol": "all", "rep": -1, "fold": -1,
                              "uid": z["uid"], "y": z["y"], "logit": np.round(z["logit"].astype(float), 5)}))
if rows:
    save(pd.concat(rows, ignore_index=True), "oof_logits_all_models.csv.gz")

print("done ->", a.out)
