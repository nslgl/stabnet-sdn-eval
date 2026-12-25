"""
Additional experiments for "Rethinking the evaluation of SDN DDoS detectors: leakage, temporal
dependence and a compact self-attentive tabular network"
=================================================================================================
Runs the additional analyses requested in the review, re-using the data loading, splits, models and
training loop of stabnet_pipeline.py (must sit in the same folder). Results are written to
results/raw/revision_runs.csv (resumable) and results/raw/rev_*.json; --report builds results/rev_tables
and results/rev_figures.

Experiments (--only <names>; default = all):
  leaksteps   component-wise leakage analysis: label -> identifiers -> duplicates -> time-aware split
  expanding   expanding-window (forward-chaining) blocked protocol, all models
  purge       purge-gap sensitivity (0 / 5 / 10 % of the class length; 2 % is the main protocol)
  groups      SD-SCADA: splits aligned to sampling instants (six interface records per instant)
  shared19    SD-VANET / SD-SCADA within-domain results on the 19 shared features + cross-domain
              results on the same target test partition
  adapt       cross-domain with per-domain normalisation and CORAL alignment
  shift       feature-distribution and class-conditional shift between the two testbeds (KS statistics)
  hp          sTAB-Net sensitivity to width D, depth L and number of heads; selection on validation
  matched     parameter-matched sTAB-Net without attention (wider FFN)
  regular     stronger regularisation / lower learning rate for sTAB-Net (early-overfitting check)
  entropy     SDN-MV without the four sliding-window entropy features
  importance  permutation feature importance (random forest and sTAB-Net)
  efficiency  parameters, model size, CPU/GPU latency, throughput, memory, scaling with #features
  conflicts   label-conflicting records per class pair and the Bayes ceiling they impose
  acf         autocorrelation of the features within each class (justifies the purge gap)
  manifest    dataset manifest: files, SHA-256, sizes, selection rules, class counts
All classical models are fitted on the training partition only (same data budget as the networks).
"""
import argparse, glob, hashlib, io, json, os, pickle, sys, time
from itertools import product

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stabnet_pipeline as P   # noqa: E402

OUT = P.OUT_DIR
CORE_CLF = ["LogReg", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
TESTBEDS = ["MobileSDNnet", "SDN_SCADAnet"]


# =============================================================================================
# store
# =============================================================================================
class RevStore:
    KEY = ["profile", "experiment", "dataset", "variant", "protocol", "fold", "seed", "model"]

    def __init__(self, profile):
        self.profile = profile
        self.raw = os.path.join(OUT, "raw"); os.makedirs(self.raw, exist_ok=True)
        self.path = os.path.join(self.raw, "revision_runs.csv")
        frames = [pd.read_csv(f) for f in glob.glob("/kaggle/input/**/raw/revision_runs.csv", recursive=True)]
        if os.path.exists(self.path):
            frames.append(pd.read_csv(self.path))
        frames = [f[f.profile == profile] for f in frames if "profile" in f]
        self.df = pd.concat(frames, ignore_index=True).drop_duplicates(self.KEY, keep="last") \
            if frames else pd.DataFrame(columns=self.KEY)
        for f in glob.glob("/kaggle/input/**/raw/rev_*.json", recursive=True):
            dst = os.path.join(self.raw, os.path.basename(f))
            if not os.path.exists(dst):
                open(dst, "wb").write(open(f, "rb").read())

    def done(self, **k):
        if self.df.empty:
            return False
        m = np.ones(len(self.df), bool)
        for c, v in k.items():
            m &= (self.df[c].astype(str) == str(v)).values
        return bool(m.any())

    def add(self, row):
        row = {"profile": self.profile, **row}
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df.to_csv(self.path, index=False)

    def dump(self, name, obj):
        json.dump(obj, open(os.path.join(self.raw, f"rev_{name}.json"), "w"), indent=1, default=float)


# =============================================================================================
# helpers
# =============================================================================================
def load(name, **kw):
    X, y_raw, info = P.load_dataset(P.DATASETS[name], **kw)
    return X, y_raw, info


def stab(**kw):
    """(constructor, kwargs, lr, wd, input) for a sTAB-Net variant"""
    lr = kw.pop("lr", 1e-3); wd = kw.pop("wd", 1e-4)
    return (P.STABNet, kw, lr, wd, "row")


def nn_spec(name):
    ctor, kw, lr, wd, fam, inp = P.NN_MODELS[name]
    return (ctor, dict(kw), lr, wd, inp)


def fit_eval(store, key, X, y, tr, va, te, nn_specs, clf_names, prof, Xs=None, Xn=None, extra=None,
             keep_model=False):
    """Trains the requested models on tr (networks: early stopping on va), evaluates once on te.
    nn_specs: {label: (ctor, kwargs, lr, wd, input)}. Classical models are fitted on tr only."""
    C = int(y.max()) + 1
    Xs = P.scale(X, tr) if Xs is None else Xs
    Xn = P.nn_inputs(X, tr, Xs) if Xn is None else Xn
    base = {**key, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "n_features": Xs.shape[1],
            **(extra or {})}
    models, win = {}, None
    for label, (ctor, kw, lr, wd, inp) in nn_specs.items():
        if store.done(**key, model=label):
            continue
        if inp == "window":
            win = win or {k: P.windows(Xn, ix) for k, ix in (("tr", tr), ("va", va), ("te", te))}
            Xtr, Xva, Xte = win["tr"], win["va"], win["te"]
        else:
            Xtr, Xva, Xte = Xn[tr], Xn[va], Xn[te]
        P.set_seed(int(key.get("seed", 0)) * 100 + int(key.get("fold", 0)))
        m = ctor(Xtr.shape[-1], C, **kw)
        if hasattr(m, "pretrain"):
            m.pretrain(Xtr, epochs=min(20, prof["epochs"]))
        m, info, hist = P.train_nn(m, Xtr, y[tr], Xva, y[va], lr, wd, prof["epochs"], prof["patience"])
        pred = P.predict_proba(m, Xte).argmax(1)
        row = {**base, "model": label, **P.scores(y[te], pred), **info,
               "val_macro_f1": f1_score(y[va], P.predict_proba(m, Xva).argmax(1), average="macro"),
               "best_epoch": int(np.argmin(hist["val"])) + 1,
               "params": sum(t.numel() for t in m.parameters() if t.requires_grad)}
        store.add(row)
        print(f"   {key.get('experiment')}/{key.get('variant')} {key.get('protocol')} f{key.get('fold')} "
              f"s{key.get('seed')} {label:30s} F1={row['macro_f1']:.4f}")
        if keep_model:
            models[label] = m
    for name, clf in P.classical_models(int(key.get("seed", 0))).items():
        if name not in clf_names or store.done(**key, model=name):
            continue
        t0 = time.perf_counter()
        try:
            clf.fit(Xs[tr], y[tr])
        except Exception as e:
            print(f"   ! {name}: {e}"); continue
        pred = np.asarray(clf.predict(Xs[te])).ravel().astype(int)
        store.add({**base, "model": name, **P.scores(y[te], pred), "train_time_s": time.perf_counter() - t0})
        print(f"   {key.get('experiment')}/{key.get('variant')} {key.get('protocol')} f{key.get('fold')} "
              f"s{key.get('seed')} {name:30s} F1={store.df.iloc[-1]['macro_f1']:.4f}")
        if keep_model:
            models[name] = clf
    return models, Xs, Xn


def encode(y_raw):
    le = LabelEncoder().fit(y_raw)
    return le.transform(y_raw), le


def folds_of(prof):
    return prof["folds"] or list(range(P.N_FOLDS))


# =============================================================================================
# experiments
# =============================================================================================
def exp_leaksteps(store, prof, names):
    """Each step removes ONE source of leakage, same seeds and same split procedure."""
    spec = {"sTAB-Net": nn_spec("sTAB-Net")}
    clfs = ["RandomForest", "XGBoost"]
    for name in names:
        cfg = P.DATASETS[name]
        steps = []
        if cfg.get("original_pipeline_label_leak"):
            steps.append(("A_label+ids", dict(keep_ids=True, label_as_feature=True), False, "random"))
        steps += [("B_ids", dict(keep_ids=True), False, "random"),
                  ("C_clean", {}, False, "random"),
                  ("D_clean_dedup", {}, True, "random"),
                  ("E_clean_blocked", {}, False, "blocked_cv"),
                  ("F_clean_dedup_blocked", {}, True, "blocked_cv")]
        for variant, kw, dedup, protocol in steps:
            X, y_raw, _ = load(name, **kw)
            if dedup:
                X, y_raw, _ = P.deduplicate(X, y_raw)
            y, _ = encode(y_raw)
            runs = ([(0, s) for s in range(prof["rep"])] if protocol == "random"
                    else [(f, 0) for f in folds_of(prof)])
            for fold, seed in runs:
                tr, va, te = P.random_split(y, seed) if protocol == "random" else P.blocked_cv_split(y, fold)
                fit_eval(store, dict(experiment="leaksteps", dataset=name, variant=variant, protocol=protocol,
                                     fold=fold, seed=seed), X, y, tr, va, te, spec, clfs, prof)


def core_specs():
    return {m: nn_spec(m) for m in P.NN_MODELS}


def exp_expanding(store, prof, names):
    for name in names:
        X, y_raw, _ = load(name); y, _ = encode(y_raw)
        for k in range(2, P.N_FOLDS):
            tr, va, te = P.expanding_split(y, k)
            fit_eval(store, dict(experiment="expanding", dataset=name, variant="expanding", protocol="expanding",
                                 fold=k, seed=0), X, y, tr, va, te, core_specs(), CORE_CLF, prof)


def exp_purge(store, prof, names):
    spec = {"sTAB-Net": nn_spec("sTAB-Net")}
    for name in names:
        X, y_raw, _ = load(name); y, _ = encode(y_raw)
        for purge in (0.0, 0.05, 0.10):
            for f in folds_of(prof):
                tr, va, te = P.blocked_cv_split(y, f, purge=purge)
                fit_eval(store, dict(experiment="purge", dataset=name, variant=f"purge_{purge:.2f}",
                                     protocol="blocked_cv", fold=f, seed=0), X, y, tr, va, te, spec,
                         ["RandomForest", "XGBoost"], prof, extra=dict(purge=purge))


def scada_groups(X, y):
    """Sampling-instant id per record: consecutive records of a class whose host counters (Windows
    performance counters, Modbus value) are identical belong to the same instant."""
    host = [c for c in X.columns if "win" in c.lower() or "modbus" in c.lower() or c == "usage_idle_cpu_total"]
    H = X[host].fillna(-1).round(6)
    key = pd.util.hash_pandas_object(H, index=False).values
    g = np.zeros(len(y), int); gid = 0
    for i in range(len(y)):
        if i > 0 and (key[i] != key[i - 1] or y[i] != y[i - 1]):
            gid += 1
        g[i] = gid
    sizes = np.bincount(g)
    stats_ = dict(host_columns=host, n_groups=int(len(sizes)), size_median=float(np.median(sizes)),
                  size_counts={int(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))})
    if not host or np.median(sizes) < 2:          # fall back to fixed blocks of six records
        g = np.concatenate([np.arange((y == c).sum()) // 6 + 10**6 * c for c in np.unique(y)])
        stats_["fallback"] = "index // 6"
    return g, stats_


def grouped_blocked_split(y, groups, fold, purge=None):
    purge = P.PURGE_GAP if purge is None else purge
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        gs = pd.unique(groups[idx]); n = len(gs); gp = int(purge * n)
        e = np.linspace(0, n, P.N_FOLDS + 1).astype(int)
        role = np.zeros(n, int); role[e[fold]:e[fold + 1]] = 2
        v = (fold + 1) % P.N_FOLDS; role[e[v]:e[v + 1]] = 1
        if gp > 0:
            near = np.convolve((role > 0).astype(int), np.ones(2 * gp + 1, int), "same") > 0
            role[(role == 0) & near] = -1
        r = dict(zip(gs, role)); rr = np.array([r[g] for g in groups[idx]])
        tr.append(idx[rr == 0]); va.append(idx[rr == 1]); te.append(idx[rr == 2])
    return [np.sort(np.concatenate(a)) for a in (tr, va, te)]


def exp_groups(store, prof, names):
    if "SDN_SCADAnet" not in names:
        return
    X, y_raw, _ = load("SDN_SCADAnet"); y, _ = encode(y_raw)
    groups, gstats = scada_groups(X, y)
    # how many instants are split across partitions by the record-level protocol?
    over = []
    for f in range(P.N_FOLDS):
        tr, va, te = P.blocked_cv_split(y, f)
        sets = [set(groups[ix]) for ix in (tr, va, te)]
        over.append(dict(fold=f, train_test=len(sets[0] & sets[2]), train_val=len(sets[0] & sets[1]),
                         val_test=len(sets[1] & sets[2]), test_groups=len(sets[2])))
    gstats["record_level_overlap"] = over
    store.dump("scada_groups", gstats)
    print("   SD-SCADA groups:", {k: v for k, v in gstats.items() if k != "record_level_overlap"}, over)
    spec = {m: nn_spec(m) for m in ("sTAB-Net", "FT-Transformer", "TabM")}
    for s in range(prof["bcv_repeats"]):
        for f in folds_of(prof):
            tr, va, te = grouped_blocked_split(y, groups, f)
            fit_eval(store, dict(experiment="groups", dataset="SDN_SCADAnet", variant="instant_aligned",
                                 protocol="blocked_cv", fold=f, seed=s), X, y, tr, va, te, spec, CORE_CLF, prof)


def testbed_shared():
    data = {}
    for n in TESTBEDS:
        X, y_raw, _ = P.load_dataset(P.DATASETS[n], counter_mode="drop")
        cols = [c for c in P.SHARED_SFLOW_COLUMNS if c in X.columns]
        data[n] = (X[cols], np.array([P.CROSS_DOMAIN[n].get(v, "?") for v in y_raw]))
    shared = sorted(set.intersection(*[set(d[0].columns) for d in data.values()]))
    le = LabelEncoder().fit(np.concatenate([d[1] for d in data.values()]))
    return {n: (d[0][shared].reset_index(drop=True), le.transform(d[1])) for n, d in data.items()}, shared, le


def exp_shared19(store, prof, names):
    if not all(n in names for n in TESTBEDS):
        return
    data, shared, le = testbed_shared()
    spec = {"sTAB-Net": nn_spec("sTAB-Net"), "FT-Transformer": nn_spec("FT-Transformer")}
    clfs = ["RandomForest", "XGBoost", "LightGBM"]
    for n, (X, y) in data.items():                       # within-domain on the shared features
        for f in folds_of(prof):
            tr, va, te = P.blocked_cv_split(y, f)
            fit_eval(store, dict(experiment="shared19", dataset=n, variant="within_blocked", protocol="blocked_cv",
                                 fold=f, seed=0), X, y, tr, va, te, spec, clfs, prof)
        for s in range(prof["rep"]):
            tr, va, te = P.temporal_split(y)
            fit_eval(store, dict(experiment="shared19", dataset=n, variant="within_temporal", protocol="temporal",
                                 fold=0, seed=s), X, y, tr, va, te, spec, clfs, prof)
    for src, tgt in [(a, b) for a in TESTBEDS for b in TESTBEDS if a != b]:   # same target partition
        Xs_, ys = data[src]; Xt_, yt = data[tgt]
        tr, va, _ = P.temporal_split(ys)
        _, _, te_t = P.temporal_split(yt)
        Xall = pd.concat([Xs_, Xt_], ignore_index=True); yall = np.concatenate([ys, yt])
        off = len(ys)
        for s in range(prof["rep"]):
            fit_eval(store, dict(experiment="shared19", dataset=f"{src}->{tgt}", variant="cross_same_partition",
                                 protocol="cross", fold=0, seed=s), Xall, yall, tr, va, off + te_t, spec, clfs, prof)
    store.dump("shared19", dict(shared_features=shared, classes=list(le.classes_)))


def coral(Xs, Xt, eps=1.0):
    """CORAL (Sun et al., 2016): whiten source features, re-colour them with the target covariance."""
    cs = np.cov(Xs, rowvar=False) + eps * np.eye(Xs.shape[1]); ct = np.cov(Xt, rowvar=False) + eps * np.eye(Xs.shape[1])
    from scipy.linalg import sqrtm
    A = np.real(np.linalg.inv(sqrtm(cs)) @ sqrtm(ct))
    return ((Xs - Xs.mean(0)) @ A + Xt.mean(0)).astype(np.float32)


def exp_adapt(store, prof, names):
    if not all(n in names for n in TESTBEDS):
        return
    data, shared, le = testbed_shared()
    spec = {"sTAB-Net": nn_spec("sTAB-Net")}
    clfs = ["RandomForest", "XGBoost"]
    for src, tgt in [(a, b) for a in TESTBEDS for b in TESTBEDS if a != b]:
        Xs_, ys = data[src]; Xt_, yt = data[tgt]
        tr, va, _ = P.temporal_split(ys)
        med_s, med_t = Xs_.iloc[tr].median(), Xt_.median()
        S = StandardScaler().fit(Xs_.iloc[tr].fillna(med_s))
        T = StandardScaler().fit(Xt_.fillna(med_t))                    # unlabelled target statistics
        Zs = np.clip(S.transform(Xs_.fillna(med_s)), -1e4, 1e4).astype(np.float32)
        variants = {
            "source_stats": (Zs, np.clip(S.transform(Xt_.fillna(med_s)), -1e4, 1e4).astype(np.float32)),
            "per_domain_stats": (Zs, np.clip(T.transform(Xt_.fillna(med_t)), -1e4, 1e4).astype(np.float32)),
        }
        Zt = variants["per_domain_stats"][1]
        variants["coral"] = (coral(Zs, Zt), Zt)
        off = len(ys); yall = np.concatenate([ys, yt]); te = np.arange(off, off + len(yt))
        for v, (A, B) in variants.items():
            Z = np.concatenate([A, B]).astype(np.float32)
            for s in range(prof["rep"]):
                fit_eval(store, dict(experiment="adapt", dataset=f"{src}->{tgt}", variant=v, protocol="cross",
                                     fold=0, seed=s), pd.DataFrame(Z), yall, tr, va, te, spec, clfs, prof,
                         Xs=Z, Xn=Z)


def exp_shift(store, prof, names):
    if not all(n in names for n in TESTBEDS):
        return
    data, shared, le = testbed_shared()
    (Xa, ya), (Xb, yb) = data[TESTBEDS[0]], data[TESTBEDS[1]]
    rows = []
    for c in shared:
        a, b = Xa[c].dropna().values, Xb[c].dropna().values
        r = dict(feature=c, ks_pooled=stats.ks_2samp(a, b).statistic,
                 median_a=float(np.median(a)), median_b=float(np.median(b)))
        for k, cl in enumerate(le.classes_):
            aa, bb = Xa[c][ya == k].dropna().values, Xb[c][yb == k].dropna().values
            r[f"ks_{cl}"] = stats.ks_2samp(aa, bb).statistic if len(aa) and len(bb) else np.nan
        # within-domain reference: first vs last temporal block of the same dataset
        for nm, (X, y) in data.items():
            tr, _, te = P.temporal_split(y)
            r[f"ks_within_{nm}"] = stats.ks_2samp(X[c].iloc[tr].dropna(), X[c].iloc[te].dropna()).statistic
        # does the feature separate the same classes in the same direction in both testbeds?
        ra = pd.Series(Xa[c].values).groupby(ya).median().rank().values
        rb = pd.Series(Xb[c].values).groupby(yb).median().rank().values
        r["class_order_spearman"] = stats.spearmanr(ra, rb).correlation if len(ra) == len(rb) else np.nan
        rows.append(r)
    store.dump("shift", dict(classes=list(le.classes_), rows=rows))


def exp_hp(store, prof, names):
    grid = [dict(d=d, n_blocks=L) for d in (64, 128, 256) for L in (1, 2, 4)]
    grid += [dict(d=128, n_blocks=4, n_heads=h) for h in (2, 4, 8)]
    for name in names:
        X, y_raw, _ = load(name); y, _ = encode(y_raw)
        for f in folds_of(prof):
            tr, va, te = P.blocked_cv_split(y, f)
            Xs = P.scale(X, tr); Xn = P.nn_inputs(X, tr, Xs)
            spec = {f"sTAB d={g['d']} L={g['n_blocks']} h={g.get('n_heads', 1)}": stab(**g) for g in grid}
            fit_eval(store, dict(experiment="hp", dataset=name, variant="grid", protocol="blocked_cv", fold=f,
                                 seed=0), X, y, tr, va, te, spec, [], prof, Xs=Xs, Xn=Xn)


def exp_matched(store, prof, names):
    spec = {"sTAB-Net / no attention, FFN x3 (param-matched)": stab(use_attn=False, ffn_mult=3),
            "sTAB-Net / no attention": stab(use_attn=False),
            "sTAB-Net": stab()}
    for name in names:
        X, y_raw, _ = load(name); y, _ = encode(y_raw)
        for s in range(prof["bcv_repeats"]):
            for f in folds_of(prof):
                tr, va, te = P.blocked_cv_split(y, f)
                fit_eval(store, dict(experiment="matched", dataset=name, variant="ablation", protocol="blocked_cv",
                                     fold=f, seed=s), X, y, tr, va, te, spec, [], prof)


def exp_regular(store, prof, names):
    spec = {"sTAB-Net / weight decay 1e-2": stab(wd=1e-2),
            "sTAB-Net / lr 1e-4": stab(lr=1e-4),
            "sTAB-Net / dropout 0.4": stab(dropout=0.4),
            "sTAB-Net / dropout 0.4 + wd 1e-2 + lr 3e-4": stab(dropout=0.4, wd=1e-2, lr=3e-4)}
    for name in names:
        X, y_raw, _ = load(name); y, _ = encode(y_raw)
        for f in folds_of(prof):
            tr, va, te = P.blocked_cv_split(y, f)
            fit_eval(store, dict(experiment="regular", dataset=name, variant="regularisation", protocol="blocked_cv",
                                 fold=f, seed=0), X, y, tr, va, te, spec, [], prof)


def exp_entropy(store, prof, names):
    if "SDNMV" not in names:
        return
    cfg = P.DATASETS["SDNMV"]
    ent = ["Src_IP_Entropy", "Dst_IP_Entropy", "Dst_Port_Entropy", "Src_Port_Entropy"]
    X, y_raw, _ = P.load_dataset(cfg); Xt, yt_raw, _ = P.load_dataset(cfg, session="test")
    n = len(y_raw)
    Xall = pd.concat([X, Xt.reindex(columns=X.columns)], ignore_index=True).drop(columns=ent, errors="ignore")
    y, _ = encode(np.concatenate([y_raw, yt_raw]))
    spec = {"sTAB-Net": nn_spec("sTAB-Net")}
    for f in folds_of(prof):
        tr, va, te = P.blocked_cv_split(y[:n], f)
        fit_eval(store, dict(experiment="entropy", dataset="SDNMV", variant="no_entropy", protocol="blocked_cv",
                             fold=f, seed=0), Xall, y, tr, va, te, spec, ["RandomForest", "XGBoost"], prof)
    for s in range(prof["rep"]):
        tr, va = P.session_split(y[:n]); te = np.arange(n, len(y))
        fit_eval(store, dict(experiment="entropy", dataset="SDNMV", variant="no_entropy", protocol="cross_session",
                             fold=0, seed=s), Xall, y, tr, va, te, spec, ["RandomForest", "XGBoost"], prof)


def perm_importance(predict, X, y, repeats, rng):
    base = f1_score(y, predict(X), average="macro")
    out = []
    for j in range(X.shape[1]):
        drops = []
        for _ in range(repeats):
            Xp = X.copy(); Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            drops.append(base - f1_score(y, predict(Xp), average="macro"))
        out.append((float(np.mean(drops)), float(np.std(drops))))
    return base, out


def exp_importance(store, prof, names):
    res = {}
    for name in names:
        X, y_raw, _ = load(name); y, le = encode(y_raw)
        tr, va, te = P.blocked_cv_split(y, 0)
        key = dict(experiment="importance", dataset=name, variant="fold0", protocol="blocked_cv", fold=0, seed=0)
        models, Xs, Xn = fit_eval(store, key, X, y, tr, va, te, {"sTAB-Net": nn_spec("sTAB-Net")}, ["RandomForest"],
                                  prof, keep_model=True)
        if "sTAB-Net" not in models or "RandomForest" not in models:
            print("   importance: models already stored, retrain skipped -> delete rows to recompute"); continue
        rng = np.random.default_rng(0)
        sub = te if len(te) <= 4000 else np.sort(rng.choice(te, 4000, replace=False))
        b_rf, imp_rf = perm_importance(lambda Z: models["RandomForest"].predict(Z), Xs[sub], y[sub], 5, rng)
        b_st, imp_st = perm_importance(lambda Z: P.predict_proba(models["sTAB-Net"], Z).argmax(1), Xn[sub], y[sub], 5, rng)
        res[name] = dict(features=list(X.columns), base_rf=b_rf, base_stab=b_st,
                         rf=imp_rf, stab=imp_st,
                         spearman=stats.spearmanr([a for a, _ in imp_rf], [a for a, _ in imp_st]).correlation)
    store.dump("importance", res)


def model_bytes(obj):
    if isinstance(obj, torch.nn.Module):
        buf = io.BytesIO(); torch.save(obj.state_dict(), buf); return buf.tell()
    return len(pickle.dumps(obj))


def exp_efficiency(store, prof, names):
    ref = "InSDN" if "InSDN" in names else names[0]
    X, y_raw, _ = load(ref); y, _ = encode(y_raw)
    tr, va, te = P.blocked_cv_split(y, 0)
    Xs = P.scale(X, tr); Xn = P.nn_inputs(X, tr, Xs); C = int(y.max()) + 1
    out = dict(reference=ref, n_features=X.shape[1], models={}, scaling=[])
    specs = {m: nn_spec(m) for m in P.NN_MODELS}
    specs["sTAB-Net (2 blocks)"] = stab(n_blocks=2)
    bs_gpu = 4096
    for label, (ctor, kw, lr, wd, inp) in specs.items():
        P.set_seed(0)
        m = ctor(X.shape[1], C, **kw)
        if inp == "window":
            xb = P.windows(Xn, te[:bs_gpu])
        else:
            xb = Xn[te[:bs_gpu]]
        r = dict(params=sum(t.numel() for t in m.parameters()), size_MB=model_bytes(m) / 2**20)
        mc = m.cpu().eval()
        with torch.no_grad():
            lat, thr = P.latency(lambda z: mc(torch.from_numpy(z)), xb[:1], xb[:1024])
        r.update(cpu_latency_ms=lat, cpu_throughput_per_s=thr)
        if torch.cuda.is_available():
            mg = m.cuda().eval(); torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                g1 = torch.from_numpy(xb[:1]).cuda(); gb = torch.from_numpy(xb).cuda()
                for _ in range(20):
                    mg(g1)
                torch.cuda.synchronize(); ts = []
                for _ in range(200):
                    t = time.perf_counter(); mg(g1); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
                torch.cuda.synchronize(); t = time.perf_counter(); mg(gb); torch.cuda.synchronize()
                r.update(gpu_latency_ms=1e3 * float(np.median(ts)), gpu_throughput_per_s=len(xb) / (time.perf_counter() - t),
                         gpu_peak_mem_MB=torch.cuda.max_memory_allocated() / 2**20)
        out["models"][label] = r
        print("   efficiency", label, {k: round(v, 3) for k, v in r.items()})
    for name, clf in P.classical_models(0).items():
        if name == "RealMLP":
            continue
        clf.fit(Xs[tr], y[tr])
        lat, thr = P.latency(lambda z: clf.predict(z), Xs[te[:1]], Xs[te[:1024]], reps=50)
        out["models"][name] = dict(size_MB=model_bytes(clf) / 2**20, cpu_latency_ms=lat, cpu_throughput_per_s=thr)
    for Fdim in (16, 32, 64, 128, 256, 512):            # scaling with the number of features
        z = np.random.randn(128, Fdim).astype(np.float32)          # batch 128 keeps attention memory bounded
        for label in ("sTAB-Net", "sTAB-Net (2 blocks)", "FT-Transformer", "TabM", "ResMLP"):
            ctor, kw, *_ = specs[label]
            m = ctor(Fdim, 4, **kw).eval()
            with torch.no_grad():
                lat, thr = P.latency(lambda q: m(torch.from_numpy(q)), z[:1], z, reps=50)
            out["scaling"].append(dict(model=label, n_features=Fdim, params=sum(t.numel() for t in m.parameters()),
                                       cpu_latency_ms=lat, cpu_throughput_per_s=thr))
    store.dump("efficiency", out)


def exp_conflicts(store, prof, names):
    res = {}
    for name in names:
        X, y_raw, _ = load(name)
        key = pd.util.hash_pandas_object(X.fillna(-9.99e9), index=False).values
        d = pd.DataFrame(dict(k=key, y=y_raw))
        n_lab = d.groupby("k").y.transform("nunique")
        conf = d[n_lab > 1]
        pairs = {}
        for _, g in conf.groupby("k"):
            labs = sorted(g.y.unique())
            for a in range(len(labs)):
                for b in range(a + 1, len(labs)):
                    p = f"{P.cls_name(name, labs[a])} / {P.cls_name(name, labs[b])}"
                    pairs[p] = pairs.get(p, 0) + len(g)
        per_class = conf.y.value_counts().to_dict()
        # Bayes ceiling: every vector predicted as its majority label (best any classifier can do)
        maj = d.groupby("k").y.agg(lambda s: s.value_counts().index[0])
        yhat = maj.loc[d.k].values
        res[name] = dict(n=len(d), n_conflicting=int(len(conf)), share=float(len(conf) / len(d)),
                         per_class={P.cls_name(name, k): int(v) for k, v in per_class.items()},
                         class_totals={P.cls_name(name, k): int(v) for k, v in d.y.value_counts().items()},
                         pairs=pairs, ceiling_acc=float(accuracy_score(d.y, yhat)),
                         ceiling_macro_f1=float(f1_score(d.y, yhat, average="macro")))
        print("   conflicts", name, {k: v for k, v in res[name].items() if k not in ("pairs",)})
    store.dump("conflicts", res)


def acf_lag(x, max_lag):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 20 or np.std(x) == 0:
        return None
    x = (x - x.mean()) / x.std(); n = len(x)
    f = np.fft.rfft(x, 2 * n); a = np.fft.irfft(f * np.conj(f))[:max_lag + 1] / n
    a = a / a[0]; bound = 1.96 / np.sqrt(n)
    below = np.where(np.abs(a[1:]) < bound)[0]
    return int(below[0] + 1) if len(below) else max_lag, a[:min(len(a), 51)].tolist()


def exp_acf(store, prof, names):
    res = {}
    for name in names:
        X, y_raw, _ = load(name)
        out = {}
        for c in np.unique(y_raw):
            idx = np.where(y_raw == c)[0]; n = len(idx); max_lag = max(5, int(0.2 * n))
            lags, curves = [], []
            for col in X.columns:
                r = acf_lag(X[col].values[idx], max_lag)
                if r is not None:
                    lags.append(r[0]); curves.append(r[1])
            lags = np.array(lags)
            out[P.cls_name(name, c)] = dict(
                n=n, purge_records=int(P.PURGE_GAP * n), median_lag=float(np.median(lags)) if len(lags) else None,
                p90_lag=float(np.percentile(lags, 90)) if len(lags) else None,
                share_within_purge=float((lags <= P.PURGE_GAP * n).mean()) if len(lags) else None,
                mean_acf=np.nanmean(np.array([cv + [np.nan] * (51 - len(cv)) for cv in curves]), 0).tolist()
                if curves else [])
        res[name] = out
        print("   acf", name, {k: (v["median_lag"], v["purge_records"], v["share_within_purge"]) for k, v in out.items()})
    store.dump("acf", res)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exp_manifest(store, prof, names):
    res = {}
    for name in names:
        cfg = P.DATASETS[name]
        files = P.resolve(cfg["path"]) + (P.resolve(cfg["test_path"]) if cfg.get("test_path") else [])
        X, y_raw, info = load(name)
        res[name] = dict(
            display=P.disp(name),
            files=[dict(file=os.path.relpath(f, "/kaggle/input") if f.startswith("/kaggle/input") else f,
                        bytes=os.path.getsize(f), sha256=sha256(f)) for f in files],
            selection={k: cfg[k] for k in ("keep_classes", "max_rows_per_class", "time_col", "target") if k in cfg},
            removed_columns=info["dropped"], n_records=len(y_raw), n_features=X.shape[1],
            features=list(X.columns),
            class_counts={P.cls_name(name, k): int(v) for k, v in pd.Series(y_raw).value_counts().items()})
    store.dump("manifest", res)
    lines = ["# Dataset manifest", ""]
    for n, r in res.items():
        lines += [f"## {r['display']}", "", "| File | Bytes | SHA-256 |", "|---|---|---|"]
        lines += [f"| {f['file']} | {f['bytes']} | `{f['sha256']}` |" for f in r["files"]]
        lines += ["", f"Records after selection: {r['n_records']}; features: {r['n_features']}; "
                      f"classes: {r['class_counts']}", f"Selection: {r['selection']}",
                  f"Removed columns: {', '.join(r['removed_columns'])}", ""]
    open(os.path.join(OUT, "DATASET_MANIFEST.md"), "w").write("\n".join(lines))


EXPERIMENTS = dict(manifest=exp_manifest, conflicts=exp_conflicts, acf=exp_acf, shift=exp_shift,
                   leaksteps=exp_leaksteps, groups=exp_groups, shared19=exp_shared19, adapt=exp_adapt,
                   purge=exp_purge, entropy=exp_entropy, matched=exp_matched, regular=exp_regular,
                   importance=exp_importance, efficiency=exp_efficiency, expanding=exp_expanding, hp=exp_hp)


# =============================================================================================
# report
# =============================================================================================
def ms(s):
    return f"{s.mean():.3f} ± {0 if len(s) < 2 else s.std():.3f}"


def fold_level_stats(main, protocol="blocked_cv", ref="sTAB-Net", experiments=("main",)):
    """Seeds are averaged within each fold (5 paired observations per dataset). The corrected
    resampled t-test (Nadeau & Bengio, 2003) accounts for overlapping training sets; we report the
    mean difference, its corrected 95% CI, the corrected p-value and the standardised effect size."""
    rows = []
    d0 = main[(main.protocol == protocol) & main.experiment.isin(experiments)]
    for ds, d in d0.groupby("dataset"):
        fm = d.groupby(["fold", "model"]).macro_f1.mean().unstack()
        if ref not in fm:
            continue
        n_tr = d.n_train.mean(); n_te = d.n_test.mean()
        for m in fm.columns:
            if m == ref:
                continue
            diff = (fm[ref] - fm[m]).dropna().values; k = len(diff)
            if k < 2:
                continue
            sd = diff.std(ddof=1); var_c = (1 / k + n_te / n_tr) * sd ** 2
            t = diff.mean() / np.sqrt(var_c) if var_c > 0 else 0.0
            p = 2 * stats.t.sf(abs(t), k - 1)
            hw = stats.t.ppf(0.975, k - 1) * np.sqrt(var_c)
            rows.append(dict(dataset=ds, model=m, folds=k, mean_diff=diff.mean(), ci_low=diff.mean() - hw,
                             ci_high=diff.mean() + hw, p_corrected=p,
                             effect_size_dz=diff.mean() / sd if sd > 0 else np.nan,
                             folds_won=int((diff > 0).sum())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = np.concatenate([P.holm(g.p_corrected.values) for _, g in out.groupby("dataset")])
    return out


def variance_decomposition(main):
    rows = []
    d = main[(main.experiment == "main") & (main.protocol == "blocked_cv")]
    for (ds, m), g in d.groupby(["dataset", "model"]):
        if g.seed.nunique() < 2:
            continue
        fold_means = g.groupby("fold").macro_f1.mean()
        within = g.groupby("fold").macro_f1.var(ddof=1).mean()
        rows.append(dict(dataset=ds, model=m, sd_between_folds=float(np.sqrt(fold_means.var(ddof=1))),
                         sd_between_seeds=float(np.sqrt(within))))
    return pd.DataFrame(rows)


def report(store):
    tdir = os.path.join(OUT, "rev_tables"); fdir = os.path.join(OUT, "rev_figures")
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    rev = store.df.copy()
    mpath = os.path.join(OUT, "raw", "raw_runs.csv")
    main = pd.read_csv(mpath) if os.path.exists(mpath) else pd.DataFrame()
    if len(main):
        main = main[main.profile == store.profile] if "profile" in main else main
        main = main[main.dataset.isin(P.DATASETS) & main.apply(
            lambda r: str(r.get("data_version", "v1")) == P.ver(r["dataset"]), axis=1)]
    save = lambda df, stem: df.to_csv(os.path.join(tdir, stem + ".csv"), index=False)
    D = lambda n: " → ".join(P.disp(x) for x in str(n).split("->"))

    if len(main):
        main = P.Store._norm(main)
        nn_main = main[(main.experiment == "main") & ~main.model.isin(CORE_CLF) & ~main.model.isin(P.ABLATIONS)]
        eqb = pd.concat([nn_main, main[(main.experiment == "main") & main.model.isin(CORE_CLF) & (main.fit == "train")]])
        old = pd.concat([nn_main, main[(main.experiment == "main") & main.model.isin(CORE_CLF) & (main.fit == "train+val")]])
        # ---- R1 equal data budget vs. first submission (classical models on train+val)
        for protocol in ("blocked_cv", "temporal", "cross_session"):
            a = eqb[eqb.protocol == protocol].groupby(["model", "dataset"]).macro_f1.mean().unstack()
            b = old[old.protocol == protocol].groupby(["model", "dataset"]).macro_f1.mean().unstack()
            if a.empty:
                continue
            t = pd.DataFrame({"model": a.index})
            for ds in a.columns:
                t[f"{P.disp(ds)} (train)"] = t.model.map(a[ds]).round(3)
                if ds in b:
                    t[f"{P.disp(ds)} (train+val)"] = t.model.map(b[ds]).round(3)
            t["rank_equal_budget"] = t.model.map(a.rank(ascending=False).mean(1)).round(2)
            if len(b):
                t["rank_train+val"] = t.model.map(b.rank(ascending=False).mean(1)).round(2)
            save(t.sort_values("rank_equal_budget"), f"R1_equal_budget_{protocol}")
        # ---- R2 fold-level statistics + variance decomposition (equal budget)
        st = fold_level_stats(eqb)
        if len(st):
            st["dataset"] = st.dataset.map(P.disp); save(st.round(4), "R2_fold_level_stats")
        vd = variance_decomposition(eqb)
        if len(vd):
            vd["dataset"] = vd.dataset.map(P.disp); save(vd.round(4), "R2_variance_folds_vs_seeds")
        cs = eqb[eqb.protocol == "cross_session"]
        if len(cs):
            save(cs.groupby(["model"]).macro_f1.agg(["mean", "std"]).reset_index().round(3), "R3_cross_session_sdnmv")

    if rev.empty:
        print("no revision runs yet"); return
    rev["dataset_disp"] = rev.dataset.map(D)
    agg = lambda d, by: d.groupby(by).macro_f1.apply(ms).unstack()

    for exp, by, stem in [
        ("leaksteps", ["dataset_disp", "model", "variant"], "R4_leakage_components"),
        ("purge", ["dataset_disp", "model", "variant"], "R5_purge_sensitivity"),
        ("groups", ["dataset_disp", "model", "variant"], "R6_scada_instant_aligned"),
        ("shared19", ["dataset_disp", "model", "variant"], "R7_shared19_within_vs_cross"),
        ("adapt", ["dataset_disp", "model", "variant"], "R8_domain_adaptation"),
        ("matched", ["model", "dataset_disp"], "R10_param_matched_ablation"),
        ("regular", ["model", "dataset_disp"], "R11_regularisation"),
        ("entropy", ["dataset_disp", "model", "protocol"], "R12_sdnmv_without_entropy"),
    ]:
        d = rev[rev.experiment == exp]
        if len(d):
            save(agg(d, by).reset_index(), stem)
    d = rev[rev.experiment == "expanding"]
    if len(d):
        g = d.groupby(["model", "dataset"]).macro_f1.mean().unstack()
        t = g.round(3); t["avg_rank"] = g.rank(ascending=False).mean(1).round(2)
        t.columns = [P.disp(c) if c in P.DATASETS else c for c in t.columns]
        save(t.reset_index().sort_values("avg_rank"), "R9_expanding_window")
        piv = d.pivot_table(index=["dataset", "fold"], columns="model", values="macro_f1")
        rk = piv.rank(axis=1, ascending=False).mean().sort_values()
        rows = [dict(model=m, mean_rank_over_blocks=round(rk[m], 2)) for m in rk.index]
        if "sTAB-Net" in piv:
            for r in rows:
                if r["model"] != "sTAB-Net":
                    dd = (piv["sTAB-Net"] - piv[r["model"]]).dropna()
                    r.update(mean_diff=round(dd.mean(), 3), wins=f"{(dd > 0).sum()}/{len(dd)}",
                             p_wilcoxon=round(stats.wilcoxon(dd).pvalue, 4) if (dd != 0).any() else 1.0)
            out = pd.DataFrame(rows)
            m = out.p_wilcoxon.notna(); out.loc[m, "p_holm"] = P.holm(out.loc[m, "p_wilcoxon"].values).round(4)
            out.attrs["friedman_p"] = stats.friedmanchisquare(*[piv[c] for c in piv.columns]).pvalue
            save(out, "R9_expanding_window_ranks")
            print(f"   expanding window: Friedman p = {out.attrs['friedman_p']:.4f}")
    d = rev[rev.experiment == "hp"]
    if len(d):
        g = d.groupby(["dataset", "model"])[["val_macro_f1", "macro_f1", "params", "best_epoch"]].mean().reset_index()
        g["selected_on_val"] = g.groupby("dataset").val_macro_f1.transform("max") == g.val_macro_f1
        g["dataset"] = g.dataset.map(P.disp); save(g.round(4), "R13_stab_hyperparameters")
    d = rev[rev.experiment.isin(["regular", "matched", "hp"])]
    if len(d) and "best_epoch" in d:
        save(d.groupby(["experiment", "model", "dataset"]).best_epoch.median().reset_index(), "R14_best_epochs")

    for name in ("conflicts", "acf", "efficiency", "importance", "shift", "scada_groups", "manifest", "shared19"):
        p = os.path.join(store.raw, f"rev_{name}.json")
        if not os.path.exists(p):
            continue
        obj = json.load(open(p))
        if name == "conflicts":
            save(pd.DataFrame([dict(dataset=P.disp(k), records=v["n"], conflicting=v["n_conflicting"],
                                    share=round(100 * v["share"], 1), ceiling_acc=round(v["ceiling_acc"], 3),
                                    ceiling_macro_f1=round(v["ceiling_macro_f1"], 3),
                                    pairs="; ".join(f"{a}: {b}" for a, b in v["pairs"].items()))
                               for k, v in obj.items()]), "R15_conflicts_ceiling")
        if name == "acf":
            save(pd.DataFrame([dict(dataset=P.disp(k), cls=c, n=v["n"], purge_records=v["purge_records"],
                                    median_decorrelation_lag=v["median_lag"], p90_lag=v["p90_lag"],
                                    share_features_within_purge=v["share_within_purge"])
                               for k, cl in obj.items() for c, v in cl.items()]), "R16_autocorrelation")
        if name == "efficiency":
            save(pd.DataFrame(obj["models"]).T.reset_index().rename(columns={"index": "model"}).round(4),
                 "R17_efficiency")
            save(pd.DataFrame(obj["scaling"]).round(4), "R18_scaling")
        if name == "importance":
            rows = []
            for ds, v in obj.items():
                for k, f in enumerate(v["features"]):
                    rows.append(dict(dataset=P.disp(ds), feature=f, rf=v["rf"][k][0], stab=v["stab"][k][0]))
                print(f"   importance {ds}: Spearman RF vs sTAB = {v['spearman']:.2f}")
            imp = pd.DataFrame(rows)
            top = imp.sort_values("rf", ascending=False).groupby("dataset").head(10)
            save(imp.round(4), "R19_importance_all"); save(top.round(4), "R19_importance_top10_rf")
        if name == "shift":
            save(pd.DataFrame(obj["rows"]).round(3).sort_values("ks_pooled", ascending=False), "R20_feature_shift")
    _figures(store, fdir)
    print("revision tables:", sorted(os.listdir(tdir)))
    import zipfile
    with zipfile.ZipFile(os.path.join(OUT, "revision_results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("raw", "rev_tables", "rev_figures"):
            for root, _, files in os.walk(os.path.join(OUT, sub)):
                for f in files:
                    if sub != "raw" or f.startswith("rev") or f == "raw_runs.csv":
                        z.write(os.path.join(root, f), os.path.relpath(os.path.join(root, f), OUT))
        if os.path.exists(os.path.join(OUT, "DATASET_MANIFEST.md")):
            z.write(os.path.join(OUT, "DATASET_MANIFEST.md"), "DATASET_MANIFEST.md")


def _figures(store, fdir):
    plt = P.mpl_setup()
    p = os.path.join(store.raw, "rev_acf.json")
    if os.path.exists(p):
        obj = json.load(open(p))
        fig, axes = plt.subplots(1, len(obj), figsize=(2.6 * len(obj) + 0.4, 2.6), sharey=True, squeeze=False)
        for ax, (ds, cl) in zip(axes[0], obj.items()):
            for k, (c, v) in enumerate(cl.items()):
                a = v["mean_acf"]
                if a:
                    ax.plot(range(len(a)), a, color=P.LINE8[k % 8], lw=1.6, label=c)
                ax.axvline(v["purge_records"], color=P.LINE8[k % 8], lw=0.8, ls=":")
            ax.axhline(0, color=P.TEXT2, lw=0.6); ax.set_title(P.disp(ds)); ax.set_xlabel("Lag (records)")
            ax.legend(fontsize=6.5, loc="upper right")
        axes[0][0].set_ylabel("Mean autocorrelation")
        fig.tight_layout(); fig.savefig(os.path.join(fdir, "figR_acf.svg")); plt.close(fig)
    p = os.path.join(store.raw, "rev_efficiency.json")
    if os.path.exists(p):
        sc = pd.DataFrame(json.load(open(p))["scaling"])
        fig, ax = plt.subplots(figsize=(4.2, 2.8))
        for k, (m, g) in enumerate(sc.groupby("model", sort=False)):
            ax.plot(g.n_features, g.cpu_latency_ms, marker="o", ms=4, color=P.LINE8[k % 8], label=m)
        ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("Number of features")
        ax.set_ylabel("CPU latency (ms/sample)"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(os.path.join(fdir, "figR_scaling.svg")); plt.close(fig)


# =============================================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=list(P.PROFILES))
    ap.add_argument("--datasets", nargs="*", default=list(P.DATASETS))
    ap.add_argument("--only", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()
    prof = P.PROFILES[a.profile]
    store = RevStore(f"{a.profile}-{P.NN_PREPROC}")
    print(f"device={P.DEVICE} profile={a.profile} datasets={a.datasets} experiments={a.only}")
    if not a.report_only:
        for e in a.only:
            print(f"\n##### {e}")
            try:
                EXPERIMENTS[e](store, prof, a.datasets)
            except Exception as ex:
                import traceback; traceback.print_exc(); print(f"!!! {e} failed: {ex}")
    report(store)


if __name__ == "__main__":
    main()
