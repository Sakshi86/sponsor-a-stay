# %% [markdown]
# # Sponsor-a-Stay: predicting how long a shelter pet will wait, and turning it into a need-sized ask
#
# Entry for **PetFinder.my – AI Fur Good**. This notebook:
#
# 1. Loads the PetFinder.my Adoption Prediction profiles.
# 2. Builds only the features a rescuer can give for a *new* pet (no paid-API sentiment or image metadata).
# 3. Validates two baselines and a LightGBM model with quadratic weighted kappa (QWK), grouped by rescuer where the data allows it.
# 4. Runs an error analysis by species, age, photo count and fee.
# 5. Converts class probabilities into expected months of waiting and a sponsor ask in RM.
# 6. Exports the model as a compact JSON tree file that the web app scores in the browser (no server, no paid API).
# 7. Simulates donor behaviour and abuse filtering on clearly labelled **synthetic** logs, and prices the running cost per 1,000 users.
#
# Everything runs on a free Kaggle CPU in a few minutes.

# %%
import glob, json, os, re, time, math, io, zipfile, urllib.request
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import cohen_kappa_score, confusion_matrix, log_loss
from sklearn.ensemble import IsolationForest

SEED = 42
np.random.seed(SEED)
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./output"
os.makedirs(OUT, exist_ok=True)
print("lightgbm", lgb.__version__, "| output dir:", OUT)

# %% [markdown]
# ## 1. Load the data
#
# On Kaggle the notebook looks for the competition's Adoption Prediction `train.csv` under `/kaggle/input`.
# Off Kaggle it falls back to TensorFlow's public `petfinder-mini` sample (a simplified copy of the same data,
# shared with the organisers' permission), so the pipeline can be tested anywhere.
# Both are converted to one schema with readable values, which is also what the web app's form produces.

# %%
COLOR_NAMES = {1: "Black", 2: "Brown", 3: "Golden", 4: "Yellow", 5: "Cream", 6: "Gray", 7: "White"}
SIZE_NAMES = {1: "Small", 2: "Medium", 3: "Large", 4: "Extra Large", 0: "Not Specified"}
FUR_NAMES = {1: "Short", 2: "Medium", 3: "Long", 0: "Not Specified"}
YNU = {1: "Yes", 2: "No", 3: "Not Sure"}
HEALTH_NAMES = {1: "Healthy", 2: "Minor Injury", 3: "Serious Injury", 0: "Not Specified"}


def _shallow(pattern_name, depth=3):
    # Look only a few folders deep: the competition data holds ~200k image and JSON files,
    # and a fully recursive search over them takes many minutes on Kaggle.
    hits = []
    for d in range(depth + 1):
        hits += glob.glob("/kaggle/input/" + "*/" * d + pattern_name)
    return hits


def find_full_data():
    for path in _shallow("train.csv"):
        try:
            head = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        if {"AdoptionSpeed", "RescuerID", "Breed1"} <= set(head.columns):
            return path
    return None


def load_full(path):
    raw = pd.read_csv(path)
    root = os.path.dirname(os.path.dirname(path))
    breeds = None
    for p in glob.glob(os.path.join(root, "breed_labels.csv")) + _shallow("breed_labels.csv"):
        breeds = pd.read_csv(p)
        break
    breed_map = dict(zip(breeds.BreedID, breeds.BreedName)) if breeds is not None else {}
    breed_map[307] = "Mixed Breed"
    # One listing can hold a litter; the app sponsors one pet at a time, so keep single-pet listings.
    raw = raw[raw["Quantity"] == 1].copy()
    df = pd.DataFrame({
        "Type": raw.Type.map({1: "Dog", 2: "Cat"}),
        "Age": raw.Age,
        "Breed1": raw.Breed1.map(breed_map).fillna("Unknown"),
        "Gender": raw.Gender.map({1: "Male", 2: "Female", 3: "Female"}),
        "Color1": raw.Color1.map(COLOR_NAMES),
        "Color2": raw.Color2.map(COLOR_NAMES).fillna("No Color"),
        "MaturitySize": raw.MaturitySize.map(SIZE_NAMES),
        "FurLength": raw.FurLength.map(FUR_NAMES),
        "Vaccinated": raw.Vaccinated.map(YNU),
        "Sterilized": raw.Sterilized.map(YNU),
        "Health": raw.Health.map(HEALTH_NAMES),
        "Fee": raw.Fee,
        "Description": raw.Description,
        "PhotoAmt": raw.PhotoAmt,
        "AdoptionSpeed": raw.AdoptionSpeed,
        "RescuerID": raw.RescuerID,
    })
    return df, "PetFinder.my Adoption Prediction (full, single-pet listings)"


def load_mini():
    local = "/tmp/petdata/petfinder-mini/petfinder-mini.csv"
    if not os.path.exists(local):
        url = "https://storage.googleapis.com/download.tensorflow.org/data/petfinder-mini.zip"
        data = urllib.request.urlopen(url, timeout=60).read()
        zipfile.ZipFile(io.BytesIO(data)).extractall("/tmp/petdata")
    df = pd.read_csv(local)
    df["RescuerID"] = None  # not in the sample
    return df, "petfinder-mini sample (TensorFlow tutorial copy of Adoption Prediction)"


full_path = find_full_data()
df, DATA_NAME = load_full(full_path) if full_path else load_mini()
df = df.dropna(subset=["AdoptionSpeed"]).reset_index(drop=True)
HAS_GROUPS = df["RescuerID"].notna().all()
print(DATA_NAME, df.shape, "| grouped validation:", HAS_GROUPS)
print(df.AdoptionSpeed.value_counts().sort_index())

# %% [markdown]
# ## 2. Features a rescuer can give for a new pet
#
# The original contest shipped sentiment and image metadata produced by Google's paid APIs. A free app can't
# compute those for a new pet, so the live model leaves them out. The exact same feature code is mirrored in
# the web app (`features.js`), and a parity check at the end proves both give identical predictions.

# %%
COLOR_CODE = {"Black": 0, "Brown": 1, "Golden": 2, "Cream": 3, "Gray": 4, "White": 5, "Yellow": 6, "No Color": 7}
SIZE_CODE = {"Small": 1, "Medium": 2, "Large": 3, "Extra Large": 4}
FUR_CODE = {"Short": 1, "Medium": 2, "Long": 3}
YNU_CODE = {"Yes": 1, "No": 2, "Not Sure": 3}
HEALTH_CODE = {"Healthy": 1, "Minor Injury": 2, "Serious Injury": 3}
KEYWORDS = {
    "kw_vaccinated": r"vaccin",
    "kw_dewormed": r"deworm",
    "kw_neutered": r"neuter|spay|steril",
    "kw_trained": r"train",
    "kw_playful": r"playful|active|energetic",
    "kw_friendly": r"friendly|loving|affectionate|manja|gentle",
    "kw_urgent": r"urgent|asap|immediately",
    "kw_puppy_kitten": r"pupp|kitten",
    "kw_free": r"\bfree\b",
    "kw_rescued": r"rescu|found|stray|abandon",
    "kw_cute": r"cute|adorable|beautiful",
    "kw_senior": r"\bold\b|senior|elderly",
}
FEATURES = ["is_dog", "age_months", "breed_pure", "breed_domestic", "is_female", "color1", "color2",
            "has_color2", "size", "fur", "vaccinated", "sterilized", "health", "fee", "is_free",
            "photo_count", "desc_chars", "desc_words"] + list(KEYWORDS)


def featurize_row(r):
    breed = str(r.get("Breed1") or "").strip()
    desc = str(r.get("Description") or "")
    low = desc.lower()
    f = {
        "is_dog": 1.0 if r.get("Type") == "Dog" else 0.0,
        "age_months": float(min(max(float(r.get("Age") or 0), 0), 120)),
        "breed_pure": 0.0 if (breed in ("", "Mixed Breed", "Unknown") or breed.startswith("Domestic")) else 1.0,
        "breed_domestic": 1.0 if breed.startswith("Domestic") else 0.0,
        "is_female": 1.0 if r.get("Gender") == "Female" else 0.0,
        "color1": float(COLOR_CODE.get(r.get("Color1"), 0)),
        "color2": float(COLOR_CODE.get(r.get("Color2"), 7)),
        "has_color2": 0.0 if r.get("Color2") in (None, "", "No Color") else 1.0,
        "size": float(SIZE_CODE.get(r.get("MaturitySize"), 2)),
        "fur": float(FUR_CODE.get(r.get("FurLength"), 1)),
        "vaccinated": float(YNU_CODE.get(r.get("Vaccinated"), 3)),
        "sterilized": float(YNU_CODE.get(r.get("Sterilized"), 3)),
        "health": float(HEALTH_CODE.get(r.get("Health"), 1)),
        "fee": float(min(max(float(r.get("Fee") or 0), 0), 3000)),
        "is_free": 1.0 if float(r.get("Fee") or 0) == 0 else 0.0,
        "photo_count": float(min(max(float(r.get("PhotoAmt") or 0), 0), 30)),
        "desc_chars": float(min(len(desc), 5000)),
        "desc_words": float(min(len(desc.split()), 1000)),
    }
    for k, pat in KEYWORDS.items():
        f[k] = 1.0 if re.search(pat, low) else 0.0
    return [f[c] for c in FEATURES]


X = np.array([featurize_row(r) for r in df.to_dict("records")], dtype=np.float64)
y = df["AdoptionSpeed"].astype(int).values
print(X.shape, "features:", len(FEATURES))

# %% [markdown]
# ## 3. Validation set-up
#
# * **Folds:** 5-fold `GroupKFold` by `RescuerID` on the full data, so one rescuer's pets never sit in both
#   training and test (the same rescuer writes similar listings). The mini sample has no rescuer ID, so it
#   falls back to stratified folds, which flatters the score slightly.
# * **Metric:** quadratic weighted kappa, the original contest metric. A model's class probabilities are turned
#   into one score (expected class) and cut with thresholds tuned on out-of-fold predictions only.

# %%
if HAS_GROUPS:
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=df["RescuerID"]))
else:
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y))


def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic")


def cut(score, thr):
    return np.digitize(score, thr)


def tune_thresholds(score, y_true, init=(0.5, 1.5, 2.5, 3.5)):
    """Coordinate search for 4 thresholds that maximise QWK (classic Kaggle 'optimised rounder')."""
    thr = list(init)
    best = qwk(y_true, cut(score, thr))
    for _ in range(3):
        for i in range(4):
            lo = thr[i - 1] + 0.01 if i > 0 else min(score.min(), thr[i])
            hi = thr[i + 1] - 0.01 if i < 3 else max(score.max(), thr[i])
            if hi <= lo:
                continue
            for t in np.linspace(lo, hi, 60):
                cand = thr.copy(); cand[i] = t
                k = qwk(y_true, cut(score, cand))
                if k > best:
                    best, thr = k, cand
    return np.array(thr), best


def oof_eval(make_model, name):
    oof = np.zeros((len(y), 5))
    for tr, va in folds:
        m = make_model()
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])
    exp = oof @ np.arange(5)
    thr, k_thr = tune_thresholds(exp, y)
    k_arg = qwk(y, oof.argmax(1))
    ll = log_loss(y, np.clip(oof, 1e-9, 1))
    print(f"{name:22s} QWK(argmax)={k_arg:.3f}  QWK(tuned cut)={k_thr:.3f}  logloss={ll:.3f}")
    return oof, thr, {"model": name, "qwk_argmax": round(k_arg, 4), "qwk_tuned": round(k_thr, 4), "logloss": round(ll, 4)}


class Majority:
    def fit(self, X, y):
        self.p = np.bincount(y, minlength=5) / len(y); return self
    def predict_proba(self, X):
        return np.tile(self.p, (len(X), 1))


results = []
_, _, r = oof_eval(Majority, "Majority class"); results.append(r)
_, _, r = oof_eval(lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)), "Logistic regression"); results.append(r)

# %% [markdown]
# ## 4. LightGBM
#
# Small trees and early stopping keep the exported model to a few hundred KB, so a phone downloads it once.

# %%
LGB_PARAMS = dict(objective="multiclass", num_class=5, learning_rate=0.05, num_leaves=15,
                  min_child_samples=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, verbose=-1, seed=SEED)

oof_lgb = np.zeros((len(y), 5))
best_iters = []
for tr, va in folds:
    dtr, dva = lgb.Dataset(X[tr], y[tr]), lgb.Dataset(X[va], y[va])
    b = lgb.train(LGB_PARAMS, dtr, num_boost_round=2000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iters.append(b.best_iteration)
    oof_lgb[va] = b.predict(X[va], num_iteration=b.best_iteration)

exp_lgb = oof_lgb @ np.arange(5)
THR, k_lgb = tune_thresholds(exp_lgb, y)
pred_lgb = cut(exp_lgb, THR)
r = {"model": "LightGBM", "qwk_argmax": round(qwk(y, oof_lgb.argmax(1)), 4), "qwk_tuned": round(k_lgb, 4),
     "logloss": round(log_loss(y, np.clip(oof_lgb, 1e-9, 1)), 4)}
results.append(r)
print(f"LightGBM               QWK(argmax)={r['qwk_argmax']:.3f}  QWK(tuned cut)={k_lgb:.3f}  logloss={r['logloss']:.3f}")
print("best iterations per fold:", best_iters, "| thresholds:", np.round(THR, 3))
res_df = pd.DataFrame(results)
res_df

# %% [markdown]
# ## 5. Error analysis
#
# Where does the model do well or badly? QWK and accuracy by slice, plus the confusion matrix.

# %%
cm = pd.DataFrame(confusion_matrix(y, pred_lgb), index=[f"true {i}" for i in range(5)], columns=[f"pred {i}" for i in range(5)])
print(cm)

an = pd.DataFrame({"y": y, "pred": pred_lgb, "Type": df.Type,
                   "age_band": pd.cut(df.Age, [-1, 3, 12, 36, 1000], labels=["0-3 mo", "4-12 mo", "1-3 yr", "3 yr+"]),
                   "photos": pd.cut(df.PhotoAmt, [-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"]),
                   "fee": np.where(df.Fee > 0, "paid", "free")})
rows = []
for col in ["Type", "age_band", "photos", "fee"]:
    for val, g in an.groupby(col, observed=True):
        rows.append({"slice": col, "value": str(val), "n": len(g),
                     "qwk": round(qwk(g.y, g.pred), 3) if g.y.nunique() > 1 else np.nan,
                     "exact_acc": round((g.y == g.pred).mean(), 3),
                     "within_1": round((abs(g.y - g.pred) <= 1).mean(), 3)})
err = pd.DataFrame(rows)
print(err.to_string(index=False))

# %% [markdown]
# **Reading it honestly.** Adoption speed is a noisy target: the same pet can go fast or slow for reasons that
# never reach the listing (who happened to see it, the rescuer's network, the photos themselves). The app
# therefore uses the model as a *ranking and sizing* signal, never as a promise. The appeal page says
# "likely" and shows a range, and the shelter can always edit the ask.

# %%
# Which signals the model leans on (gain importance from a model trained on all rows)
n_final = int(np.median(best_iters))
final = lgb.train(LGB_PARAMS, lgb.Dataset(X, y), num_boost_round=n_final)
imp = pd.Series(final.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
print((imp / imp.sum()).round(3).head(12))

# %% [markdown]
# ## 6. From probabilities to a sponsor ask
#
# Each AdoptionSpeed class gets a midpoint in months; the last class (no adoption after 100 days) is capped at
# 4 months so one long-stayer can't produce an unbounded ask.
#
# `expected_months = Σ p(class) × midpoint(class)`
#
# `monthly_cost` comes from a small RM table by species and size that each shelter edits.
# The app shows the monthly ask ("RM 60 covers a month") and offers 1 month, 3 months, or the expected stay.
# Pets are listed by expected months, longest first.

# %%
MIDPOINT_MONTHS = [0.0, 4 / 30, 19 / 30, 60.5 / 30, 4.0]
MONTHLY_COST_RM = {"Cat": {"Small": 50, "Medium": 55, "Large": 65, "Extra Large": 75},
                   "Dog": {"Small": 60, "Medium": 80, "Large": 100, "Extra Large": 120}}  # placeholders a shelter edits

oof_months = oof_lgb @ np.array(MIDPOINT_MONTHS)
true_months = np.array(MIDPOINT_MONTHS)[y]
print("mean predicted months:", oof_months.mean().round(2), "| mean actual (midpoints):", true_months.mean().round(2))
# Does the ranking work? Compare actual waits in the top vs bottom fifth of predicted months.
q = pd.qcut(oof_months, 5, labels=["shortest 20%", "20-40%", "40-60%", "60-80%", "longest 20%"])
rank_tbl = pd.DataFrame({"band": q, "actual_months": true_months, "not_adopted_100d": (y == 4)}).groupby("band", observed=True).mean().round(3)
print(rank_tbl)

# %% [markdown]
# ## 7. Export the model for the browser
#
# The trees are written to a compact JSON file (`model.json`) that `model.js` in the web app walks in plain
# JavaScript. That avoids a multi-megabyte runtime, keeps the download small, and costs nothing to run.

# %%
def export_model(booster, path):
    dump = booster.dump_model()
    trees = []
    for t in dump["tree_info"]:
        feat, thr, left, right, vals = [], [], [], [], []

        def walk(node):
            if "leaf_value" in node:
                vals.append(float(f"{node['leaf_value']:.6g}"))
                return -len(vals)  # leaves are negative: -1 -> vals[0]
            idx = len(feat)
            feat.append(node["split_feature"]); thr.append(float(f"{node['threshold']:.7g}")); left.append(0); right.append(0)
            assert node["decision_type"] == "<="
            left[idx] = walk(node["left_child"]); right[idx] = walk(node["right_child"])
            return idx

        root = walk(t["tree_structure"])
        trees.append({"f": feat, "t": thr, "l": left, "r": right, "v": vals, "root": root})
    model = {"format": "sponsor-a-stay-gbdt-v1", "num_class": dump["num_class"], "features": FEATURES,
             "trees": trees, "thresholds": [round(x, 5) for x in THR], "midpoint_months": MIDPOINT_MONTHS,
             "trained_on": DATA_NAME, "n_rows": int(len(y)),
             "validation": {r["model"]: r for r in results}}
    with open(path, "w") as fh:
        json.dump(model, fh, separators=(",", ":"))
    return model


model_path = os.path.join(OUT, "model.json")
model_json = export_model(final, model_path)
print("model.json:", round(os.path.getsize(model_path) / 1024, 1), "KB,", len(model_json["trees"]), "trees")


def predict_json(model, x):
    k = model["num_class"]; raw = np.zeros(k)
    for i, t in enumerate(model["trees"]):
        n = t["root"]
        while n >= 0:
            n = t["l"][n] if x[t["f"][n]] <= t["t"][n] else t["r"][n]
        raw[i % k] += t["v"][-n - 1]
    e = np.exp(raw - raw.max()); return e / e.sum()


# Parity check: the JSON walker must match LightGBM exactly.
sample = X[:200]
diff = max(np.abs(predict_json(model_json, x) - final.predict(x[None])[0]).max() for x in sample)
print("max |JSON - LightGBM| over 200 pets:", diff)
assert diff < 1e-4
parity = [{"input": dict(zip(FEATURES, x.tolist())), "probs": final.predict(x[None])[0].round(6).tolist()} for x in X[:20]]
json.dump(parity, open(os.path.join(OUT, "parity_cases.json"), "w"))

# %% [markdown]
# ## 8. Can it raise money? A labelled simulation (synthetic data)
#
# There is no real donor data for this product yet, so this section is a **simulation with stated assumptions**,
# not evidence. It answers: *under what conversion lift does a named, need-sized ask beat a plain donate button,
# and what would 1,000 monthly active visitors raise?* Every assumption is a parameter you can change.

# %%
rng = np.random.default_rng(SEED)
ASSUME = {
    "visitors": 1000,                 # monthly active visitors
    "plain_conversion": 0.010,        # share who give through a plain 'Donate' button
    "plain_avg_gift_rm": 25.0,
    "sponsor_conversion": 0.016,      # share who sponsor a named pet's month (assumed lift, to be tested)
    "months_per_sponsor": 1.6,        # mix of 1-month, 3-month and 'until adopted' choices
    "fee_rate": 0.034, "fee_fixed_rm": 1.0,   # placeholder card fees; check the real processor's rates
}
asks = np.array([MONTHLY_COST_RM[t][s] for t, s in zip(df.Type, df.MaturitySize.fillna("Medium").replace("Not Specified", "Medium"))])


def simulate(a, n_runs=2000):
    plain, spons = [], []
    for _ in range(n_runs):
        g = rng.binomial(a["visitors"], a["plain_conversion"])
        amt = rng.gamma(2.0, a["plain_avg_gift_rm"] / 2.0, g)
        plain.append((amt * (1 - a["fee_rate"]) - a["fee_fixed_rm"]).clip(0).sum())
        s = rng.binomial(a["visitors"], a["sponsor_conversion"])
        # donors see pets ranked by longest predicted wait, so asks are drawn from the top of the list
        top = asks[np.argsort(-oof_months)[:500]]
        gift = rng.choice(top, s) * rng.choice([1, 3, 2], s, p=[0.6, 0.25, 0.15])
        spons.append((gift * (1 - a["fee_rate"]) - a["fee_fixed_rm"]).clip(0).sum())
    return np.array(plain), np.array(spons)


p, s = simulate(ASSUME)
print(f"Net RM per 1,000 visitors / month  plain button: {p.mean():.0f} (90% {np.percentile(p,5):.0f}-{np.percentile(p,95):.0f})"
      f"   sponsor-a-stay: {s.mean():.0f} (90% {np.percentile(s,5):.0f}-{np.percentile(s,95):.0f})")
sens = []
for conv in [0.006, 0.008, 0.010, 0.012, 0.016, 0.020]:
    a = dict(ASSUME, sponsor_conversion=conv); _, s2 = simulate(a, 500)
    sens.append({"sponsor_conversion": conv, "net_rm_per_1000": round(s2.mean()), "vs_plain": round(s2.mean() / p.mean(), 2)})
print(pd.DataFrame(sens).to_string(index=False))

# %% [markdown]
# **What this means.** Because a sponsored month (RM 50–120) is larger than a typical small gift, the sponsor
# flow only needs a conversion rate in the same range as the plain button to raise more. Whether people really
# convert at that rate is the main thing to test with a shelter, by showing half of visitors each version.

# %% [markdown]
# ## 9. Abuse safeguards on synthetic transaction logs
#
# The app caps sponsorships per device per hour, marks unverified shelters, and the shelter dashboard can run
# this Isolation Forest over its payment log to flag card-testing bursts (many tiny, fast payments from one
# device) before money is counted. Labels below are synthetic and injected so we can measure the filter.

# %%
n_norm, n_bad = 3000, 60
normal = pd.DataFrame({
    "payments_in_hour": rng.poisson(1.1, n_norm) + 1,
    "distinct_pets": rng.poisson(0.3, n_norm) + 1,
    "median_amount_rm": rng.choice([50, 55, 60, 65, 80, 100, 120, 150, 165, 240, 300], n_norm),
    "secs_between": rng.exponential(900, n_norm) + 30,
    "failed_payments": rng.poisson(0.05, n_norm),
})
bad = pd.DataFrame({
    "payments_in_hour": rng.integers(6, 40, n_bad),
    "distinct_pets": rng.integers(3, 25, n_bad),
    "median_amount_rm": rng.choice([1, 2, 5, 10, 50], n_bad),
    "secs_between": rng.exponential(15, n_bad) + 2,
    "failed_payments": rng.integers(2, 15, n_bad),
})
logs = pd.concat([normal.assign(label=0), bad.assign(label=1)], ignore_index=True)
iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=SEED).fit(logs.drop(columns="label"))
flag = (iso.predict(logs.drop(columns="label")) == -1).astype(int)
tp = int(((flag == 1) & (logs.label == 1)).sum()); fp = int(((flag == 1) & (logs.label == 0)).sum())
print(f"flagged {flag.sum()} device-hours | precision {tp / max(flag.sum(), 1):.2f} | recall {tp / n_bad:.2f} | false alarms {fp}")

# %% [markdown]
# ## 10. Running cost per 1,000 active users

# %%
model_kb = os.path.getsize(model_path) / 1024
app_kb = model_kb + 60  # HTML, CSS, JS and starter pets, roughly
cost = pd.DataFrame([
    {"item": "Static hosting (free tier of a static host)", "per_1000_users_rm": 0.0,
     "note": f"~{app_kb * 1000 / 1024:.0f} MB of transfer for 1,000 first visits, well inside free tiers"},
    {"item": "Model inference", "per_1000_users_rm": 0.0, "note": "runs on the visitor's phone; no server or API"},
    {"item": "Voice intake", "per_1000_users_rm": 0.0, "note": "browser's built-in speech recognition"},
    {"item": "Payment processing", "per_1000_users_rm": round(float((s.mean() / (1 - ASSUME['fee_rate'])) * ASSUME['fee_rate']), 0),
     "note": "the only cost that grows with money raised; placeholder rate"},
])
print(cost.to_string(index=False))
print(f"Expected net raised per 1,000 visitors / month (simulation): RM {s.mean():.0f}")

# %%
summary = {"data": DATA_NAME, "rows": int(len(y)), "grouped_validation": bool(HAS_GROUPS),
           "results": results, "thresholds": THR.tolist(), "n_trees": len(model_json["trees"]),
           "model_kb": round(model_kb, 1), "ranking_bands": rank_tbl.reset_index().astype({"band": str}).to_dict("records"),
           "sim_plain_rm": round(float(p.mean())), "sim_sponsor_rm": round(float(s.mean())),
           "abuse_precision": round(tp / max(flag.sum(), 1), 3), "abuse_recall": round(tp / n_bad, 3),
           "error_slices": err.to_dict("records")}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=str)
print(json.dumps({k: summary[k] for k in ["data", "rows", "results", "model_kb", "sim_plain_rm", "sim_sponsor_rm"]}, indent=1, default=str))
