"""
sTAB-Net -- leakage-aware evaluation of DDoS detectors on SDN traffic
=====================================================================

One script runs every model and writes the main tables (CSV + LaTeX) and figures (SVG) of the paper
"Rethinking the evaluation of SDN DDoS detectors: leakage, temporal dependence and a compact
self-attentive tabular network".

Datasets  : SD-VANET (MobileSDNnet.xlsx), SD-SCADA (SDN_SCADAnet.xlsx), InSDN (public),
            SDN-MV-Entropy (public; first session for all protocols, second session = independent test)
Protocols : blocked_cv (primary: per-class contiguous time blocks, purged, rotated)
            temporal   (forward split: last 20% of every class session is test)
            cross_session (SDN-MV: train on session 1, test on the entire session 2)
            random     (reported only to quantify how much it inflates results)
Analyses  : evaluation pitfalls ("original pipeline": identifiers kept, random split, and for
            SD-SCADA the label column left among the features), duplicate-controlled
            evaluation, cross-domain transfer SD-VANET <-> SD-SCADA, ablation, efficiency
Models    : sTAB-Net (+5 ablations), FT-Transformer, TabM, ResMLP, DeepMLP, WinTransformer, WinGRU,
            SCARF-MLP, RealMLP (pytabkit), LogReg, RandomForest, XGBoost, LightGBM, CatBoost
            All models are fitted on the same training partition (--classical-fit train, default);
            --classical-fit train+val reproduces the unequal data budget of the first version.

Usage
-----
  python stabnet_pipeline.py --profile quick             # smoke test, minutes
  python stabnet_pipeline.py --profile full              # all experiments of the paper (GPU)
  python stabnet_pipeline.py --datasets InSDN            # a subset of datasets
  python stabnet_pipeline.py --report-only               # rebuild tables/figures from raw/
Finished runs are skipped, so an interrupted session can be resumed. Dataset paths are set in
DATASETS below (default: Kaggle input folders).

Outputs (results/)
------------------
  tables/  CSV + LaTeX tables, raw/ raw_runs.csv (one row per model x run) and sTAB-Net
  predictions/histories (.npz), figures/ SVG figures, results.zip
  The mapping from file names to the numbering in the paper is given in README.md.
"""
import argparse, copy, glob, json, math, os, re, time, warnings, zipfile
from itertools import product

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.io import loadmat
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_curve, auc)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================================
# 0. CONFIGURATION
# =============================================================================================
DATASETS = {
    "MobileSDNnet": dict(
        path="/kaggle/input/**/MobileSDNnet.xlsx", kind="excel", target="target",
        # interface / switch identifiers and static descriptors (not traffic behaviour)
        drop_cols=["ifname", "ifindex", "of_dpid", "of_port", "ifdirection", "iftype",
                   "ifspeed", "ifoperstatus", "ifadminstatus"],
        entity_cols=["of_dpid", "ifindex"], time_col=None, display="SD-VANET",
        source="Türkoğlu et al. (2022)"),
    "SDN_SCADAnet": dict(
        path="/kaggle/input/**/SDN_SCADAnet.xlsx", kind="excel", target="class",
        drop_cols=["Unnamed: 0", "analyzer_uptime_ms",
                   "ifspeed"],                 # static interface descriptor (v2)
        drop_prefixes=["analyzer_"],          # sFlow-RT collector's own JVM/HTTP statistics
        entity_cols=[], time_col=None, display="SD-SCADA", data_version="v2",
        original_pipeline_label_leak=True),   # a common bug: numeric 'class' column left among the features
    "InSDN": dict(
        path="/kaggle/input/**/InSDN_DatasetCSV/*.csv", kind="csv", target="Label",
        drop_cols=["Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port"],
        entity_cols=[], time_col="Timestamp", time_dayfirst=True, display="InSDN",
        # BFA/BOTNET/U2R/Web-Attack have too few flows for 5 time blocks per class -> excluded
        keep_classes=["Normal", "DoS", "DDoS", "Probe"],
        max_rows_per_class=12_000),           # systematic subsample per class, time order kept
    # SDN-MV-Entropy (Rahman & Khan, Mendeley Data 2026, doi:10.17632/fkz6yc635m.2): Mininet/Ryu,
    # CICFlowMeter flows; two independent capture sessions (train / unseen test, different attack
    # rates). Each session = 4 captures (one attack type each, benign traffic interleaved).
    "SDNMV": dict(
        path="/kaggle/input/**/train_clean_csv/*.csv", test_path="/kaggle/input/**/test_clean_csv/*.csv",
        kind="csv", target="Label",
        drop_cols=["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Protocol_Name", "Binary_Label"],
        entity_cols=[], time_col="Timestamp", time_format="%d/%m/%Y %I:%M:%S %p", no_counters=True,
        display="SDN-MV"),
}

# Readable class names for figures/tables. Fill in the codes of VANET and SCADA
# (which code is normal / TCP / UDP / ICMP flood); unknown codes are shown as-is.
CLASS_NAMES = {
    "MobileSDNnet": {"normal": "Normal", "tcp_flood": "TCP", "udp_flood": "UDP", "icmp_flood": "ICMP"},
    "SDN_SCADAnet": {"1": "Normal", "2": "TCP", "3": "UDP", "4": "ICMP"},
    "SDNMV": {"BENIGN": "Normal", "DDoS-SYN": "SYN", "DDoS-UDP": "UDP", "DDoS-ICMP": "ICMP",
              "DDoS-SYN-LowRate": "SYN-LowRate"},
}

# Cross-domain (Table 6): MobileSDNnet and SDN_SCADAnet were collected with sFlow-RT on OVS
# and share identical column names. Needs a shared label space -> fill SCADA's codes.
SHARED_SFLOW_COLUMNS = [
    "ifinucastpkts", "ifoutdiscards", "ifoututilization", "ifinerrors", "eth_fcserrors",
    "ifoutpkts", "ifindiscards", "ifouterrors", "ifoutucastpkts", "ifinutilization",
    "ifinoctets", "ifinmulticastpkts", "ifoutoctets", "ifinpkts", "eth_alignmenterrors",
    "ovs_dp_missrate", "app_conn_open", "ovs_dp_lost", "app_mem_used", "ovs_dp_hits",
    "ovs_dp_masks", "ovs_dp_hitrate", "ovs_dp_maskhitsperpacket", "ovs_mask_hits",
    "app_fd_open", "ovs_dp_flows", "ovs_dp_misses", "app_usertime", "app_systemtime"]
CROSS_DOMAIN = {
    "MobileSDNnet": {"normal": "normal", "tcp_flood": "tcp", "udp_flood": "udp", "icmp_flood": "icmp"},
    "SDN_SCADAnet": {"1": "normal", "2": "tcp", "3": "udp", "4": "icmp"},
}

LEAKY_PATTERNS = r"^(unnamed.*|index|id|row_id|timestamp|time|date|datetime|label|attack)$"
COUNTER_MODE = "diff"          # cumulative counters -> per-step increments
PURGE_GAP = 0.02
TRAIN, VAL, TEST = 0.65, 0.15, 0.20
N_FOLDS = 5
EFFICIENCY_REF = "InSDN"
# Data budget of the classical models. "train": fitted on the training partition only, i.e. on exactly
# the data the networks are trained on (the validation partition is used by the networks for early
# stopping only). "train+val": the setting of the first submission (training + validation partition).
CLASSICAL_FIT = "train"
CLASSICAL_NAMES = ["LogReg", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]      # dataset whose feature count is used for params/latency in Table 5

# Input transform for the NEURAL models. "quantile" (QuantileTransformer -> normal, fitted on the
# training rows only) is the standard preprocessing of the FT-Transformer / TabM papers and makes
# networks robust to the heavy-tailed traffic counters. Trees/LogReg always use standard scaling.
NN_PREPROC = "quantile"        # "quantile" | "standard"

PROFILES = {
    #             blocked repeats, temporal/random repeats, epochs, patience, ablation repeats
    "full":  dict(bcv_repeats=2, rep=3, epochs=60, patience=10, abl_repeats=1, folds=None),
    "quick": dict(bcv_repeats=1, rep=1, epochs=3, patience=2, abl_repeats=1, folds=[0, 1]),
}
BATCH = 256
OUT_DIR = "results"

# =============================================================================================
# 1. DATA
# =============================================================================================
def ver(name):
    return DATASETS.get(name, {}).get("data_version", "v1")


def art(name):
    """artifact file prefix; unchanged for v1 so results of earlier runs are reused"""
    return name if ver(name) == "v1" else f"{name}-{ver(name)}"


def deduplicate(X, y_raw):
    """Drop feature vectors that occur with more than one label, then keep the first
    occurrence of every remaining exact duplicate (time order preserved)."""
    Xf = X.fillna(-9.99e9)
    key = pd.util.hash_pandas_object(Xf, index=False).values
    lab = pd.Series(y_raw)
    conflict = lab.groupby(key).transform("nunique").values > 1
    dup = pd.Series(key).duplicated().values
    keep = ~conflict & ~dup
    stats = dict(n_raw=int(len(X)), n_unique=int((~pd.Series(key).duplicated()).sum()),
                 n_conflicting=int(conflict.sum()), n_kept=int(keep.sum()))
    return X[keep].reset_index(drop=True), y_raw[keep], stats


def resolve(path):
    hits = sorted(glob.glob(path, recursive=True))
    if not hits:
        raise FileNotFoundError(f"No file matches {path} -- add the dataset as a Kaggle input")
    return hits


def load_dataset(cfg, counter_mode=None, keep_ids=False, label_as_feature=False, session="train"):
    """Returns X (DataFrame), y_raw (str array), info. Row order = time order.
    keep_ids / label_as_feature reproduce the OLD pipeline (only for the pitfall analysis)."""
    counter_mode = counter_mode or COUNTER_MODE
    files = resolve(cfg["test_path"] if session == "test" else cfg["path"])
    if cfg["kind"] == "mat":
        arr = loadmat(files[0])[cfg["mat_key"]]
        df = pd.DataFrame(arr[:, :-1], columns=[f"f{i}" for i in range(arr.shape[1] - 1)])
        df["__y"] = arr[:, -1]
    else:
        if cfg["kind"] == "excel":
            df = pd.read_excel(files[0])
        else:
            df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
        df.columns = [str(c).strip() for c in df.columns]
        df = df.rename(columns={cfg["target"]: "__y"})
    if cfg.get("time_col"):
        t = (pd.to_datetime(df[cfg["time_col"]], errors="coerce", format=cfg["time_format"])
             if cfg.get("time_format") else
             pd.to_datetime(df[cfg["time_col"]], errors="coerce", dayfirst=cfg.get("time_dayfirst", False)))
        df = df.assign(__t=t).sort_values("__t", kind="stable").drop(columns="__t").reset_index(drop=True)
    df["__y"] = df["__y"].astype(str).str.strip()
    if cfg.get("keep_classes"):
        df = df[df["__y"].isin(cfg["keep_classes"])].reset_index(drop=True)
    if cfg.get("max_rows_per_class"):
        cap = cfg["max_rows_per_class"]
        keep = np.concatenate([idx[::int(np.ceil(len(idx) / cap))] if len(idx) > cap else idx
                               for idx in (np.where(df["__y"].values == c)[0] for c in df["__y"].unique())])
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    if cfg.get("max_rows") and len(df) > cfg["max_rows"]:
        df = df.iloc[::int(np.ceil(len(df) / cfg["max_rows"]))].reset_index(drop=True)
    y_raw = df["__y"].values
    ent = [c for c in cfg.get("entity_cols", []) if c in df]
    entity = df[ent].astype(str).agg("|".join, axis=1) if ent else pd.Series("all", index=df.index)

    if keep_ids:
        drop = [c for c in df.columns if c in ("__y", cfg.get("time_col"))]
    else:
        drop = [c for c in df.columns if c == "__y" or c in cfg.get("drop_cols", [])
                or c == cfg.get("time_col")
                or any(str(c).startswith(p) for p in cfg.get("drop_prefixes", []))
                or re.search(LEAKY_PATTERNS, str(c), re.I)]
    X = df.drop(columns=drop)
    for c in X.columns:
        if X[c].dtype == object:
            num = pd.to_numeric(X[c], errors="coerce")
            X[c] = (LabelEncoder().fit_transform(X[c].astype(str))
                    if keep_ids and num.isna().mean() > 0.5 else num)
    X = X.select_dtypes(include=np.number).replace([np.inf, -np.inf], np.nan)
    if label_as_feature:
        X["__label_column__"] = pd.to_numeric(df["__y"], errors="coerce")
    X = X.loc[:, X.nunique() > 1]

    counters = [] if (keep_ids or cfg.get("no_counters")) else find_counters(X, entity)
    if counters and counter_mode == "drop":
        X = X.drop(columns=counters)
    elif counters and counter_mode == "diff":
        d = X[counters].groupby(entity.values).diff()
        X[counters] = d.where(d >= 0)
        X = X.rename(columns={c: c + "_delta" for c in counters})
    X = X.loc[:, X.nunique() > 1]
    return X, y_raw, dict(dropped=[c for c in drop if c != "__y"], counters=counters)


def find_counters(X, entity, thr=0.98):
    out = []
    for c in X.columns:
        if X[c].nunique() < 50:
            continue
        d = X[c].groupby(entity.values).diff().dropna()
        if len(d) and (d >= 0).mean() > thr and (d > 0).mean() > 0.5:
            out.append(c)
    return out


def blocked_cv_split(y, fold, purge=None):
    purge = PURGE_GAP if purge is None else purge
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]; n = len(idx); g = int(purge * n) if purge > 0 else 0
        e = np.linspace(0, n, N_FOLDS + 1).astype(int)
        role = np.zeros(n, int)
        role[e[fold]:e[fold + 1]] = 2
        v = (fold + 1) % N_FOLDS
        role[e[v]:e[v + 1]] = 1
        if g > 0:
            near = np.convolve((role > 0).astype(int), np.ones(2 * g + 1, int), "same") > 0
            role[(role == 0) & near] = -1
        tr.append(idx[role == 0]); va.append(idx[role == 1]); te.append(idx[role == 2])
    return [np.sort(np.concatenate(a)) for a in (tr, va, te)]


def expanding_split(y, k, purge=None):
    """Expanding window within each class: train = blocks 0..k-2, val = block k-1, test = block k
    (k = 2..N_FOLDS-1); purge gaps before val and test. Never trains on data after the test block."""
    purge = PURGE_GAP if purge is None else purge
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]; n = len(idx); g = int(purge * n)
        e = np.linspace(0, n, N_FOLDS + 1).astype(int)
        tr.append(idx[:max(1, e[k - 1] - g)]); va.append(idx[e[k - 1]:max(e[k - 1] + 1, e[k] - g)])
        te.append(idx[e[k]:e[k + 1]])
    return [np.sort(np.concatenate(a)) for a in (tr, va, te)]


def session_split(y_train):
    """Cross-session protocol: the whole training session is used (first 85% of each class for
    training, last 15% for validation); the independent test session is evaluated separately."""
    tr, va = [], []
    for c in np.unique(y_train):
        idx = np.where(y_train == c)[0]; n = len(idx); a = int(0.85 * n)
        g = int(PURGE_GAP * n)
        tr.append(idx[:a]); va.append(idx[a + g:])
    return [np.sort(np.concatenate(a)) for a in (tr, va)]


def temporal_split(y):
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]; n = len(idx); g = int(PURGE_GAP * n)
        a = int(TRAIN * n); b = a + g + int(VAL * n)
        tr.append(idx[:a]); va.append(idx[a + g:b]); te.append(idx[b + g:])
    return [np.sort(np.concatenate(a)) for a in (tr, va, te)]


def random_split(y, seed):
    idx = np.arange(len(y))
    tmp, te = train_test_split(idx, test_size=TEST, stratify=y, random_state=seed)
    tr, va = train_test_split(tmp, test_size=VAL / (1 - TEST), stratify=y[tmp], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def scale(X, tr):
    Xv = X.values.astype(np.float64)
    med = np.nanmedian(Xv[tr], axis=0); med = np.where(np.isnan(med), 0, med)
    Xv = np.where(np.isnan(Xv), med, Xv)
    sc = StandardScaler().fit(Xv[tr])
    return np.clip(sc.transform(Xv), -1e4, 1e4).astype(np.float32)


def quantile(X, tr):
    from sklearn.preprocessing import QuantileTransformer
    Xv = X.values.astype(np.float64)
    med = np.nanmedian(Xv[tr], axis=0); med = np.where(np.isnan(med), 0, med)
    Xv = np.where(np.isnan(Xv), med, Xv)
    qt = QuantileTransformer(n_quantiles=min(1000, len(tr)), output_distribution="normal",
                             subsample=10**9, random_state=0).fit(Xv[tr])
    return qt.transform(Xv).astype(np.float32)


def nn_inputs(X, tr, Xs):
    return quantile(X, tr) if NN_PREPROC == "quantile" else Xs


def windows(Xs, idx, T=16, max_gap=5):
    """Sliding windows over the rows of ONE split, in time order. A window never crosses into
    another split and is cut at gaps > max_gap rows. Uses no labels (no leakage)."""
    out = np.empty((len(idx), T, Xs.shape[1]), np.float32)
    seg_start = 0
    for j in range(len(idx)):
        if j > 0 and idx[j] - idx[j - 1] > max_gap:
            seg_start = j
        lo = max(seg_start, j - T + 1)
        w = Xs[idx[lo:j + 1]]
        if len(w) < T:
            w = np.concatenate([np.repeat(w[:1], T - len(w), 0), w])
        out[j] = w
    return out


# =============================================================================================
# 2. MODELS
# =============================================================================================
class STABNet(nn.Module):
    """sTAB-Net: per-feature linear tokens + learned feature embedding -> L residual pre-LN blocks
    (single-head self-attention + FFN) -> mean pooling -> MLP head. Switches = ablations."""
    def __init__(self, n_features, n_classes, d=128, n_blocks=4, n_heads=1, dropout=0.2,
                 pooling="mean", use_pe=True, use_attn=True, ffn_mult=1):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_features, d) / math.sqrt(d))
        self.b = nn.Parameter(torch.zeros(n_features, d))
        self.pe = nn.Parameter(torch.randn(1, n_features, d) * 0.02) if use_pe else None
        self.cls = nn.Parameter(torch.zeros(1, 1, d)) if pooling == "cls" else None
        self.pooling, self.use_attn = pooling, use_attn
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            n1=nn.LayerNorm(d) if use_attn else nn.Identity(),
            att=nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True) if use_attn else nn.Identity(),
            dr=nn.Dropout(dropout), n2=nn.LayerNorm(d),
            mlp=nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Dropout(dropout),
                              nn.Linear(ffn_mult * d, d), nn.Dropout(dropout))))
            for _ in range(n_blocks))
        self.head = nn.Sequential(nn.Linear(d, d), nn.BatchNorm1d(d), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x):
        h = x.unsqueeze(-1) * self.W + self.b
        if self.pe is not None:
            h = h + self.pe
        if self.cls is not None:
            h = torch.cat([self.cls.expand(h.size(0), -1, -1), h], 1)
        for b in self.blocks:
            if self.use_attn:
                z = b["n1"](h); h = h + b["dr"](b["att"](z, z, z, need_weights=False)[0])
            h = h + b["mlp"](b["n2"](h))
        return self.head(h[:, 0] if self.pooling == "cls" else h.mean(1))


class FTTransformer(nn.Module):
    """FT-Transformer, default configuration of Gorishniy et al. (2021): d=192, 3 blocks, 8 heads,
    ReGLU FFN (x4/3), attention dropout 0.2, FFN dropout 0.1, [CLS] readout, pre-norm
    (no attention norm in the first block)."""
    def __init__(self, n_features, n_classes, d=192, n_blocks=3, n_heads=8):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_features, d) / math.sqrt(d))
        self.b = nn.Parameter(torch.randn(n_features, d) / math.sqrt(d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
        h = int(d * 4 / 3)
        self.blocks = nn.ModuleList(nn.ModuleDict(dict(
            n1=nn.LayerNorm(d) if i else nn.Identity(),
            att=nn.MultiheadAttention(d, n_heads, dropout=0.2, batch_first=True),
            n2=nn.LayerNorm(d), l1=nn.Linear(d, 2 * h), l2=nn.Linear(h, d), dr=nn.Dropout(0.1)))
            for i in range(n_blocks))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, n_classes))

    def forward(self, x):
        t = torch.cat([x.unsqueeze(-1) * self.W + self.b, self.cls.expand(x.size(0), -1, -1)], 1)
        for b in self.blocks:
            z = b["n1"](t); t = t + b["att"](z, z, z, need_weights=False)[0]
            a, g = b["l1"](b["n2"](t)).chunk(2, -1)
            t = t + b["l2"](b["dr"](a * F.relu(g)))
        return self.out(t[:, -1])


class BELinear(nn.Module):
    def __init__(self, din, dout, k):
        super().__init__()
        self.W = nn.Linear(din, dout, bias=False)
        self.r = nn.Parameter(torch.randint(0, 2, (k, din)).float() * 2 - 1)
        self.s = nn.Parameter(torch.ones(k, dout))
        self.bias = nn.Parameter(torch.zeros(k, dout))

    def forward(self, x):                                   # x: (B, k, din)
        return self.W(x * self.r) * self.s + self.bias


class TabM(nn.Module):
    """TabM (Gorishniy et al., 2025): MLP with BatchEnsemble parameter sharing, k=32 members
    trained jointly; prediction = mean of member probabilities. 3 blocks x 512, dropout 0.1."""
    def __init__(self, n_features, n_classes, d=512, n_blocks=3, k=32, dropout=0.1):
        super().__init__()
        self.k = k
        layers, din = [], n_features
        for _ in range(n_blocks):
            layers += [BELinear(din, d, k), nn.ReLU(), nn.Dropout(dropout)]; din = d
        self.body = nn.Sequential(*layers)
        self.head = BELinear(d, n_classes, k)

    def forward(self, x):
        return self.head(self.body(x.unsqueeze(1).expand(-1, self.k, -1)))   # (B, k, C)


class ResMLP(nn.Module):
    """Residual MLP (ResMLP): 8 pre-normalized residual blocks of width 256, GELU, dropout 0.3."""
    def __init__(self, n_features, n_classes, d=256, n_blocks=8, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(n_features, d)
        self.blocks = nn.ModuleList(nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, d), nn.GELU(),
                                                  nn.Dropout(dropout), nn.Linear(d, d), nn.Dropout(dropout))
                                    for _ in range(n_blocks))
        self.out = nn.Sequential(nn.BatchNorm1d(d), nn.GELU(), nn.Linear(d, n_classes))

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)


class DeepMLP(nn.Module):
    def __init__(self, n_features, n_classes, hidden=(512, 256, 128), dropout=0.4):
        super().__init__()
        L, p = [], n_features
        for h in hidden:
            L += [nn.Linear(p, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]; p = h
        self.net = nn.Sequential(*L, nn.Linear(p, n_classes))

    def forward(self, x):
        return self.net(x)


class WinTransformer(nn.Module):
    """WinTransformer: BERT-style encoder over windows of T=16 consecutive records with [CLS] readout."""
    def __init__(self, n_features, n_classes, T=16, d=256, n_layers=4, n_heads=8, dropout=0.3):
        super().__init__()
        self.proj = nn.Linear(n_features, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, T + 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x):                                   # x: (B, T, F)
        h = torch.cat([self.cls.expand(x.size(0), -1, -1), self.proj(x)], 1) + self.pos
        return self.out(self.enc(h)[:, 0])


class WinGRU(nn.Module):
    """Lightweight temporal baseline: one-layer GRU (hidden 128) over the same T=16 record windows
    as WinTransformer; last hidden state -> LayerNorm -> linear classifier."""
    def __init__(self, n_features, n_classes, hidden=128, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):                                   # x: (B, T, F)
        return self.out(self.gru(x)[0][:, -1])


class SCARFMLP(nn.Module):
    """Self-supervised baseline (SCARF, Bahri et al., 2022): an MLP encoder is first pre-trained with
    a contrastive loss between each training row and a corrupted copy (60% of the features replaced by
    values drawn from their empirical marginals, training rows only, no labels), then fine-tuned."""
    def __init__(self, n_features, n_classes, d=256, dropout=0.1):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n_features, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(),
                                 nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.proj = nn.Sequential(nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x):
        return self.head(self.enc(x))

    def pretrain(self, X, epochs=20, corruption=0.6, tau=1.0, lr=1e-3):
        self.to(DEVICE).train()
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.proj.parameters()), lr=lr)
        Xt = torch.from_numpy(X)
        for _ in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), BATCH):
                b = perm[i:i + BATCH]
                if len(b) < 2:
                    continue
                x = Xt[b].to(DEVICE)
                rows = torch.randint(0, len(Xt), (len(b), X.shape[1]))
                donor = Xt[rows, torch.arange(X.shape[1])].to(DEVICE)      # draws from each marginal
                m = torch.rand_like(x) < corruption
                xc = torch.where(m, donor, x)
                z1 = F.normalize(self.proj(self.enc(x)), dim=1); z2 = F.normalize(self.proj(self.enc(xc)), dim=1)
                logits = z1 @ z2.t() / tau
                loss = F.cross_entropy(logits, torch.arange(len(b), device=DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
        return self


# name: (constructor, kwargs, lr, weight_decay, family, input)   input: "row" | "window"
NN_MODELS = {
    "sTAB-Net":       (STABNet, {}, 1e-3, 1e-4, "attention", "row"),
    "FT-Transformer": (FTTransformer, {}, 1e-4, 1e-5, "attention", "row"),
    "TabM":           (TabM, {}, 2e-3, 3e-4, "mlp", "row"),
    "ResMLP":         (ResMLP, {}, 1e-3, 1e-4, "mlp", "row"),
    "DeepMLP":        (DeepMLP, {}, 1e-3, 1e-4, "mlp", "row"),
    "WinTransformer": (WinTransformer, {}, 1e-4, 1e-5, "attention", "window"),
    "WinGRU":         (WinGRU, {}, 1e-3, 1e-4, "recurrent", "window"),
    "SCARF-MLP":      (SCARFMLP, {}, 1e-3, 1e-5, "self-supervised", "row"),
}
ABLATIONS = {
    "sTAB-Net / 4 heads":          dict(n_heads=4),
    "sTAB-Net / [CLS] pooling":    dict(pooling="cls"),
    "sTAB-Net / no feature emb.":  dict(use_pe=False),
    "sTAB-Net / no attention":     dict(use_attn=False),
    "sTAB-Net / 2 blocks":         dict(n_blocks=2),
}
FAMILY = {"LogReg": "tree/linear", "RandomForest": "tree/linear", "XGBoost": "tree/linear",
          "LightGBM": "tree/linear", "CatBoost": "tree/linear", "RealMLP": "mlp"}


def classical_models(seed):
    m = {"LogReg": LogisticRegression(max_iter=3000),
         "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)}
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, tree_method="hist", random_state=seed, verbosity=0)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = LGBMClassifier(n_estimators=500, learning_rate=0.05, random_state=seed, verbose=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier
        m["CatBoost"] = CatBoostClassifier(iterations=600, random_seed=seed, verbose=0, thread_count=-1)
    except ImportError:
        pass
    try:
        from pytabkit import RealMLP_TD_Classifier
        m["RealMLP"] = RealMLP_TD_Classifier(random_state=seed, verbosity=0,
                                             device="cuda" if DEVICE.type == "cuda" else "cpu")
    except Exception:
        pass
    return m


# =============================================================================================
# 3. TRAINING / EVALUATION
# =============================================================================================
def set_seed(s):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def to_proba(out):
    return F.softmax(out, -1).mean(1) if out.dim() == 3 else F.softmax(out, -1)


def nn_loss(out, y):
    if out.dim() == 3:                                       # ensemble: mean member loss
        return F.cross_entropy(out.reshape(-1, out.size(-1)), y.repeat_interleave(out.size(1)))
    return F.cross_entropy(out, y)


@torch.no_grad()
def predict_proba(model, X, bs=2048):
    model.eval()
    return torch.cat([to_proba(model(torch.from_numpy(X[i:i + bs]).to(DEVICE))).cpu()
                      for i in range(0, len(X), bs)]).numpy()


def train_nn(model, Xtr, ytr, Xva, yva, lr, wd, epochs, patience):
    """Early stopping and LR schedule use VALIDATION data only; test data never enters here."""
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, patience // 3))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    best, state, wait, hist = np.inf, None, 0, {"train": [], "val": []}
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt)); tl, tn = 0.0, 0
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            if len(b) < 2:
                continue
            loss = nn_loss(model(Xt[b].to(DEVICE)), yt[b].to(DEVICE))
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tl += loss.item() * len(b); tn += len(b)
        p = predict_proba(model, Xva)
        vl = float(F.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-8)), torch.from_numpy(yva).long()))
        hist["train"].append(tl / max(tn, 1)); hist["val"].append(vl); sch.step(vl)
        if vl < best - 1e-4:
            best, wait = vl, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    info = dict(train_time_s=time.perf_counter() - t0, epochs_run=ep + 1,
                peak_gpu_mem_MB=torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else np.nan)
    model.load_state_dict(state)
    return model, info, hist


def latency(fn, x1, xb, reps=200):
    """Median single-sample CPU latency (1 thread) and batch throughput."""
    nthr = torch.get_num_threads(); torch.set_num_threads(1)
    for _ in range(10):
        fn(x1)
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(x1); ts.append(time.perf_counter() - t)
    t = time.perf_counter(); fn(xb); tb = time.perf_counter() - t
    torch.set_num_threads(nthr)
    return 1e3 * float(np.median(ts)), len(xb) / tb


def nn_efficiency(model, Xte):
    m = copy.deepcopy(model).cpu().eval()
    p = sum(t.numel() for t in m.parameters() if t.requires_grad)
    with torch.no_grad():
        f = lambda x: m(torch.from_numpy(x))
        lat, thr = latency(f, Xte[:1], Xte[:1024])
    return dict(params=p, cpu_latency_ms=lat, cpu_throughput=thr)


def clf_efficiency(clf, Xte):
    if hasattr(clf, "n_jobs"):
        try:
            clf.set_params(n_jobs=1)
        except Exception:
            pass
    lat, thr = latency(lambda x: clf.predict(x), Xte[:1], Xte[:1024], reps=50)
    return dict(cpu_latency_ms=lat, cpu_throughput=thr)


def scores(y, pred):
    return dict(acc=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average="macro"),
                bal_acc=balanced_accuracy_score(y, pred), mcc=matthews_corrcoef(y, pred))


# =============================================================================================
# 4. EXPERIMENT RUNNER (resumable)
# =============================================================================================
class Store:
    def __init__(self, out, profile):
        self.profile = profile
        self.raw = os.path.join(out, "raw"); os.makedirs(self.raw, exist_ok=True)
        self.path = os.path.join(self.raw, "raw_runs.csv")
        key = ["profile", "data_version", "experiment", "dataset", "protocol", "fold", "seed", "model", "fit"]
        frames = [pd.read_csv(f) for f in glob.glob("/kaggle/input/**/raw/raw_runs.csv", recursive=True)]
        if frames:
            print(f"merged earlier results: {sum(len(f) for f in frames)} rows from /kaggle/input")
        for f in frames:
            if "data_version" not in f:
                f["data_version"] = "v1"
        if os.path.exists(self.path):
            loc = pd.read_csv(self.path)
            if "data_version" not in loc:
                loc["data_version"] = "v1"
            if "profile" in loc:
                frames.append(loc)
        frames = [self._norm(f) for f in frames if "profile" in f]
        frames = [f for f in frames if set(key) <= set(f.columns)]    # ignore files of other scripts
        frames = [f[f.profile == profile] for f in frames]          # never mix quick and full
        self.df = pd.concat(frames, ignore_index=True).drop_duplicates(key, keep="last") \
            if frames else pd.DataFrame()
        earlier = (glob.glob(f"/kaggle/input/**/raw/*_{profile}.npz", recursive=True) +
                   glob.glob("/kaggle/input/**/raw/*meta.json", recursive=True))
        for f in earlier:                                  # artifacts of earlier runs / uploaded zips
            dst = os.path.join(self.raw, os.path.basename(f))
            if not os.path.exists(dst):
                with open(f, "rb") as a, open(dst, "wb") as b:
                    b.write(a.read())

    @staticmethod
    def _norm(f):
        """rows written before the 'fit' column existed: classical models used train+val, except the
        'budget' experiment (train only), which becomes the main experiment with fit='train'."""
        f = f.copy()
        f["fit"] = (f["fit"] if "fit" in f else pd.Series(np.nan, index=f.index)).astype(object)
        clf = f.model.isin(CLASSICAL_NAMES)
        if "fit_data" in f:
            f.loc[f.fit.isna() & clf, "fit"] = f.loc[f.fit.isna() & clf, "fit_data"].astype(object)
        bud = f.experiment == "budget"
        f.loc[bud & f.fit.isna(), "fit"] = "train"
        f.loc[bud, "experiment"] = "main"
        f.loc[f.fit.isna() & clf, "fit"] = "train+val"
        f.loc[f.fit.isna(), "fit"] = "train"
        return f

    def done(self, **k):
        if self.df.empty:
            return False
        m = np.ones(len(self.df), bool)
        for c, v in k.items():
            m &= (self.df[c].astype(str) == str(v)).values
        return m.any()

    def add(self, row):
        row = {"profile": self.profile, **row}
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.df.to_csv(self.path, index=False)


def run_dataset(name, prof, store, experiment="main"):
    cfg = DATASETS[name]
    pitfall = experiment == "pitfall"
    X, y_raw, info = load_dataset(cfg, keep_ids=pitfall,
                                  label_as_feature=pitfall and cfg.get("original_pipeline_label_leak", False))
    if experiment == "main":                      # duplicate statistics for Table 3
        _, _, dst = deduplicate(X, y_raw)
        json.dump(dst, open(os.path.join(store.raw, f"{art(name)}_dedup_meta.json"), "w"), indent=1)
    if experiment == "dedup":
        X, y_raw, dst = deduplicate(X, y_raw)
        json.dump(dst, open(os.path.join(store.raw, f"{art(name)}_dedup_meta.json"), "w"), indent=1)
        print(f"    dedup: {dst}")
    n_session = len(y_raw)
    if cfg.get("test_path") and experiment in ("main", "budget"):
        # independent test session, aligned to the training-session feature space
        Xt_, yt_raw, _ = load_dataset(cfg, session="test")
        X = pd.concat([X, Xt_.reindex(columns=X.columns)], ignore_index=True)
        y_raw = np.concatenate([y_raw, yt_raw])
    le = LabelEncoder().fit(y_raw); y = le.transform(y_raw); C = len(le.classes_)
    if experiment == "main":
        json.dump(dict(n=n_session, n_features=X.shape[1], classes=list(le.classes_),
                       class_counts=np.bincount(y[:n_session], minlength=C).tolist(),
                       n_test_session=len(y) - n_session,
                       test_session_counts=np.bincount(y[n_session:], minlength=C).tolist(), dropped=info["dropped"],
                       counters=info["counters"], features=list(X.columns)),
                  open(os.path.join(store.raw, f"{art(name)}_meta.json"), "w"), indent=1)
    ys = y[:n_session]                              # within-session protocols use the training session
    print(f"\n=== [{experiment}] {name}: n={n_session} (+{len(y) - n_session} test session) features={X.shape[1]} classes={C} "
          f"| dropped={len(info['dropped'])} counters={len(info['counters'])}")

    folds = prof["folds"] or list(range(N_FOLDS))
    plan = []
    if pitfall:   # old pipeline: random split, RF + sTAB-Net
        plan += [("random", 0, s, ["sTAB-Net"], ["RandomForest"]) for s in range(prof["rep"])]
    elif experiment == "dedup":   # robustness: blocked CV on de-duplicated data, one seed, no ablations
        plan += [("blocked_cv", f, 0, list(NN_MODELS), None) for f in folds]
    elif experiment == "budget":  # equal data budget: classical models fitted on the training partition only
        no_rm = [m for m in classical_models(0) if m != "RealMLP"]
        plan += [("blocked_cv", f, s, [], no_rm) for s in range(prof["bcv_repeats"]) for f in folds]
        if n_session < len(y):
            plan += [("cross_session", 0, s, [], no_rm) for s in range(prof["rep"])]
    else:
        for s in range(prof["bcv_repeats"]):
            for f in folds:
                abl = list(ABLATIONS) if s < prof["abl_repeats"] else []
                plan.append(("blocked_cv", f, s, list(NN_MODELS) + abl, None))
        for s in range(prof["rep"]):
            plan.append(("temporal", 0, s, list(NN_MODELS), None))
            plan.append(("random", 0, s, list(NN_MODELS), None))
            if n_session < len(y):
                plan.append(("cross_session", 0, s, list(NN_MODELS), None))

    for protocol, fold, seed, nn_names, clf_names in plan:
        if protocol == "cross_session":
            tr, va = session_split(ys); te = np.arange(n_session, len(y))
        else:
            tr, va, te = (blocked_cv_split(ys, fold) if protocol == "blocked_cv" else
                          temporal_split(ys) if protocol == "temporal" else random_split(ys, seed))
        Xs = scale(X, tr)
        Xn = nn_inputs(X, tr, Xs)
        base = dict(fit="train", data_version=ver(name), experiment=experiment, dataset=name, protocol=protocol, fold=fold, seed=seed,
                    n_train=len(tr), n_val=len(va), n_test=len(te), n_classes=C, n_features=X.shape[1])
        win = None
        for mname in nn_names:
            if store.done(fit="train", data_version=ver(name), experiment=experiment, dataset=name, protocol=protocol, fold=fold, seed=seed, model=mname):
                continue
            if mname in ABLATIONS:
                ctor, kw, lr, wd, fam, inp = STABNet, ABLATIONS[mname], 1e-3, 1e-4, "ablation", "row"
            else:
                ctor, kw, lr, wd, fam, inp = NN_MODELS[mname]
            if inp == "window":
                win = win or {k: windows(Xn, ix) for k, ix in (("tr", tr), ("va", va), ("te", te))}
                Xtr, Xva, Xte = win["tr"], win["va"], win["te"]
            else:
                Xtr, Xva, Xte = Xn[tr], Xn[va], Xn[te]
            set_seed(seed * 100 + fold)
            model = ctor(Xtr.shape[-1], C, **kw)
            t_pre = time.perf_counter()
            if hasattr(model, "pretrain"):                          # self-supervised, training rows only
                model.pretrain(Xtr, epochs=min(20, prof["epochs"]))
            t_pre = time.perf_counter() - t_pre
            model, tinfo, hist = train_nn(model, Xtr, y[tr], Xva, y[va], lr, wd, prof["epochs"], prof["patience"])
            tinfo["train_time_s"] += t_pre
            proba = predict_proba(model, Xte)                       # single test evaluation
            pred = proba.argmax(1)
            row = {**base, "model": mname, "family": fam, **scores(y[te], pred), **tinfo,
                   "val_macro_f1": f1_score(y[va], predict_proba(model, Xva).argmax(1), average="macro"),
                   "best_epoch": int(np.argmin(hist["val"])) + 1}
            if protocol == "blocked_cv" and seed == 0 and fold == folds[0] and experiment == "main":
                row.update(nn_efficiency(model, Xte))
            if mname == "sTAB-Net" and protocol == "blocked_cv" and seed == 0 and experiment == "main":
                np.savez_compressed(os.path.join(store.raw, f"{art(name)}_stab_fold{fold}_{store.profile}.npz"),
                                    y=y[te], proba=proba, classes=le.classes_,
                                    hist_train=np.array(hist["train"]), hist_val=np.array(hist["val"]))
            store.add(row)
            print(f"  {protocol:10s} f{fold} s{seed} {mname:28s} macroF1={row['macro_f1']:.4f}")
        for mname, clf in classical_models(seed).items():
            if clf_names is not None and mname not in clf_names:
                continue
            fitmode = "train" if (mname == "RealMLP" or CLASSICAL_FIT == "train") else "train+val"
            if store.done(fit=fitmode, data_version=ver(name), experiment=experiment, dataset=name, protocol=protocol, fold=fold, seed=seed, model=mname):
                continue
            t0 = time.perf_counter()
            try:
                if mname == "RealMLP":
                    clf.fit(Xs[tr], y[tr], X_val=Xs[va], y_val=y[va])
                elif fitmode == "train":                              # same data as the networks see
                    clf.fit(Xs[tr], y[tr])
                else:
                    clf.fit(Xs[np.r_[tr, va]], y[np.r_[tr, va]])
            except Exception as e:
                print(f"  ! {mname} failed: {e}"); continue
            tt = time.perf_counter() - t0
            pred = np.asarray(clf.predict(Xs[te])).ravel().astype(int)
            row = {**base, "model": mname, "family": FAMILY.get(mname, "tree/linear"),
                   **scores(y[te], pred), "train_time_s": tt, "fit": fitmode}
            if protocol == "blocked_cv" and seed == 0 and fold == folds[0] and experiment == "main":
                row.update(clf_efficiency(clf, Xs[te]))
            store.add(row)
            print(f"  {protocol:10s} f{fold} s{seed} {mname:28s} macroF1={row['macro_f1']:.4f}")


def run_cross_domain(prof, store):
    names = [n for n in CROSS_DOMAIN if n in DATASETS]
    if len(names) < 2:
        print("\n[cross-domain] skipped: fill CROSS_DOMAIN label maps for at least two datasets.")
        return
    data = {}
    for n in names:
        X, y_raw, _ = load_dataset(DATASETS[n], counter_mode="drop")
        cols = [c for c in SHARED_SFLOW_COLUMNS if c in X.columns]
        data[n] = (X[cols], np.array([CROSS_DOMAIN[n].get(v, "?") for v in y_raw]))
    shared = sorted(set.intersection(*[set(d[0].columns) for d in data.values()]))
    le = LabelEncoder().fit(np.concatenate([d[1] for d in data.values()]))
    print(f"\n[cross-domain] {len(shared)} shared sFlow features")
    for src, tgt in product(names, names):
        if src == tgt:
            continue
        Xs_, ys = data[src][0][shared], le.transform(data[src][1])
        Xt_, yt = data[tgt][0][shared], le.transform(data[tgt][1])
        tr, va, _ = temporal_split(ys)
        med = Xs_.iloc[tr].median()
        sc = StandardScaler().fit(Xs_.iloc[tr].fillna(med))       # source statistics only
        A = lambda D: np.clip(sc.transform(D.fillna(med)), -1e4, 1e4).astype(np.float32)
        Xsa, Xta = A(Xs_), A(Xt_)
        if NN_PREPROC == "quantile":
            from sklearn.preprocessing import QuantileTransformer
            qt = QuantileTransformer(n_quantiles=min(1000, len(tr)), output_distribution="normal",
                                     subsample=10**9, random_state=0).fit(Xs_.iloc[tr].fillna(med))
            Q = lambda D: qt.transform(D.fillna(med)).astype(np.float32)
            Xsn, Xtn = Q(Xs_), Q(Xt_)
        else:
            Xsn, Xtn = Xsa, Xta
        for seed in range(prof["rep"]):
            key = dict(data_version=f"{ver(src)}{ver(tgt)}", experiment="cross", dataset=f"{src}->{tgt}",
                       protocol="cross", fold=0, seed=seed)
            for mname in ["sTAB-Net", "FT-Transformer"]:
                if store.done(**key, model=mname, fit="train"):
                    continue
                ctor, kw, lr, wd, fam, _ = NN_MODELS[mname]
                set_seed(seed)
                m, _, _ = train_nn(ctor(len(shared), len(le.classes_), **kw), Xsn[tr], ys[tr], Xsn[va], ys[va],
                                   lr, wd, prof["epochs"], prof["patience"])
                store.add({**key, "model": mname, "fit": "train", **scores(yt, predict_proba(m, Xtn).argmax(1))})
            for mname, clf in classical_models(seed).items():
                if mname not in ("RandomForest", "XGBoost", "LightGBM") or store.done(**key, model=mname, fit=CLASSICAL_FIT):
                    continue
                fit_ix = tr if CLASSICAL_FIT == "train" else np.r_[tr, va]
                clf.fit(Xsa[fit_ix], ys[fit_ix])
                store.add({**key, "model": mname, "fit": CLASSICAL_FIT,
                           **scores(yt, np.asarray(clf.predict(Xta)).ravel().astype(int))})


# =============================================================================================
# 5. TABLES
# =============================================================================================
def disp(name):
    return DATASETS.get(name, {}).get("display", name)


def cls_name(ds, c):
    return CLASS_NAMES.get(ds, {}).get(str(c), str(c))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p)
    out[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return out


def to_latex(df, path, caption, label, bold=None):
    cols = list(df.columns)
    lines = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\small", r"\begin{tabular}{" + "l" + "c" * (len(cols) - 1) + "}", r"\toprule",
             " & ".join(str(c).replace("_", r"\_").replace("%", r"\%") for c in cols) + r" \\", r"\midrule"]
    for i, r in df.iterrows():
        cells = []
        for c in cols:
            v = str(r[c]).replace("_", r"\_").replace("±", r"$\pm$").replace("†", r"$^\dagger$").replace("%", r"\%")
            if bold is not None and bold.get((i, c)):
                v = r"\textbf{" + v + "}"
            cells.append(v)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(lines))


def save_table(df, stem, caption, label, tdir, bold=None):
    df.to_csv(os.path.join(tdir, stem + ".csv"), index=False)
    to_latex(df.reset_index(drop=True), os.path.join(tdir, stem + ".tex"), caption, label, bold)


def significance(df, protocol="blocked_cv", ref="sTAB-Net"):
    out = []
    for ds, d in df[(df.experiment == "main") & (df.protocol == protocol)].groupby("dataset"):
        piv = d.pivot_table(index=["fold", "seed"], columns="model", values="macro_f1").dropna(axis=1)
        if ref not in piv:
            continue
        rows = []
        for m in piv.columns:
            if m == ref:
                continue
            diff = piv[ref] - piv[m]
            p = stats.wilcoxon(piv[ref], piv[m]).pvalue if (diff != 0).any() and len(diff) > 1 else 1.0
            rows.append(dict(dataset=ds, model=m, n_pairs=len(diff), mean_diff=diff.mean(), p=p))
        if rows:
            r = pd.DataFrame(rows); r["p_holm"] = holm(r.p.values); out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def build_tables(df, store, tdir):
    main = df[df.experiment == "main"]
    datasets = [d for d in DATASETS if d in set(main.dataset)]
    core = list(NN_MODELS) + [m for m in ["RealMLP", "LogReg", "RandomForest", "XGBoost", "LightGBM", "CatBoost"]
                              if m in set(main.model)]

    # ---- Table 3: datasets
    rows = []
    for d in datasets:
        p = os.path.join(store.raw, f"{art(d)}_meta.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        dist = ", ".join(f"{cls_name(d, c)}: {n}" for c, n in zip(m["classes"], m["class_counts"]))
        dp = os.path.join(store.raw, f"{art(d)}_dedup_meta.json")
        dd = json.load(open(dp)) if os.path.exists(dp) else {}
        rows.append({"Dataset": disp(d), "Records": m["n"],
                     "Unique records": dd.get("n_unique", "–"),
                     "Conflicting records": dd.get("n_conflicting", "–"),
                     "Features": m["n_features"], "Classes": len(m["classes"]),
                     "Class distribution": dist, "Removed columns": len(m["dropped"])})
    if rows:
        save_table(pd.DataFrame(rows), "table3_datasets", "Datasets after leakage-aware preprocessing.",
                   "tab:datasets", tdir)

    # ---- Table 4 (+S2 acc, S3 temporal): mean ± std, best bold, † = significantly worse than sTAB-Net
    sig = significance(df)
    sig_raw = sig.copy()
    if len(sig):
        sig = sig.assign(dataset=sig.dataset.map(disp)).rename(columns={
            "dataset": "Dataset", "model": "Model", "n_pairs": "Pairs", "mean_diff": "Mean difference",
            "p": "p", "p_holm": "p (Holm)"})
        save_table(sig.round(4), "tableS4_significance",
                   "Wilcoxon signed-rank tests vs. sTAB-Net (blocked CV, Holm-corrected).", "tab:sig", tdir)

    def perf_table(protocol, metric, stem, caption, label, mark_sig, src=None):
        src = main if src is None else src
        d0 = src[(src.protocol == protocol) & src.model.isin(core)]
        if d0.empty:
            return
        g = d0.groupby(["model", "dataset"])[metric].agg(["mean", "std"]).reset_index()
        tab, bold = pd.DataFrame({"Model": [m for m in core if m in set(g.model)]}), {}
        ranks = g.pivot(index="model", columns="dataset", values="mean").rank(ascending=False)
        for ds in [d for d in datasets if d in set(d0.dataset)]:
            gd = g[g.dataset == ds].set_index("model")
            col = disp(ds)
            vals = []
            for m in tab.Model:
                if m not in gd.index:
                    vals.append("–"); continue
                s = f"{gd.loc[m, 'mean']:.3f} ± {0 if np.isnan(gd.loc[m, 'std']) else gd.loc[m, 'std']:.3f}"
                if mark_sig and len(sig_raw) and m != "sTAB-Net":
                    q = sig_raw[(sig_raw.dataset == ds) & (sig_raw.model == m)]
                    if len(q) and q.p_holm.iloc[0] < 0.05 and q.mean_diff.iloc[0] > 0:
                        s += "†"
                vals.append(s)
            tab[col] = vals
            if len(gd):
                best = gd["mean"].idxmax()
                bold[(tab.index[tab.Model == best][0], col)] = True
        tab["Avg. rank"] = [f"{ranks.loc[m].mean():.2f}" if m in ranks.index else "–" for m in tab.Model]
        save_table(tab, stem, caption, label, tdir, bold)

    perf_table("blocked_cv", "macro_f1", "table4_main_results",
               "Macro-F1 (mean ± std over folds × seeds) under purged blocked time-series CV. "
               "Bold: best per dataset. †: significantly lower than sTAB-Net (Wilcoxon, Holm, p<0.05).",
               "tab:main", True)
    perf_table("blocked_cv", "acc", "tableS2_accuracy", "Accuracy under blocked CV.", "tab:acc", False)
    dd = df[df.experiment == "dedup"]
    if len(dd):
        perf_table("blocked_cv", "macro_f1", "tableS6_dedup",
                   "Macro-F1 (mean ± std over five folds) under blocked CV after removing exact duplicates "
                   "and feature vectors with conflicting labels.", "tab:dedup", False, src=dd)
    perf_table("cross_session", "macro_f1", "table_cross_session",
               "Macro-F1 (mean ± std over three seeds) when training on the first capture session and testing "
               "on the independent second session.", "tab:session", False)
    perf_table("temporal", "macro_f1", "tableS3_temporal",
               "Macro-F1 under the single forward temporal split (robustness check).", "tab:temporal", False)

    # ---- Table 5: ablation + efficiency
    bcv = main[main.protocol == "blocked_cv"]
    names = ["sTAB-Net"] + list(ABLATIONS) + [m for m in core if m != "sTAB-Net"]
    rows = []
    for m in names:
        d = bcv[bcv.model == m]
        if d.empty:
            continue
        eff = d[(d.dataset == EFFICIENCY_REF) & d.get("cpu_latency_ms", pd.Series(dtype=float)).notna()]
        e = eff.iloc[0] if len(eff) else None
        f1 = d.groupby("dataset").macro_f1.mean()
        rows.append({"Model": m,
                     "Params": f"{int(e['params']):,}" if e is not None and "params" in e and not pd.isna(e["params"]) else "–",
                     "CPU latency (ms/sample)": f"{e['cpu_latency_ms']:.2f}" if e is not None else "–",
                     "Train time (s)": f"{d.train_time_s.mean():.1f}",
                     **{disp(ds): f"{f1.get(ds, np.nan):.3f}" for ds in datasets},
                     "Mean macro-F1": f"{f1.mean():.3f}"})
    if rows:
        save_table(pd.DataFrame(rows), "table5_ablation_efficiency",
                   f"Ablation and efficiency. Params/latency measured on {disp(EFFICIENCY_REF)} "
                   "(single CPU thread, batch size 1); macro-F1 under blocked CV.", "tab:ablation", tdir)

    # ---- Table 6: cross-domain
    cd = df[df.experiment == "cross"]
    if len(cd):
        t = cd.groupby(["dataset", "model"]).macro_f1.agg(["mean", "std"]).reset_index()
        t["v"] = t["mean"].map("{:.3f}".format) + " ± " + t["std"].fillna(0).map("{:.3f}".format)
        piv = t.pivot(index="dataset", columns="model", values="v").reset_index()
        piv["dataset"] = piv["dataset"].map(lambda s: " → ".join(disp(x) for x in s.split("->")))
        save_table(piv.rename(columns={"dataset": "Source → Target"}), "table6_cross_domain",
                   "Cross-domain macro-F1 on the shared sFlow feature space (trained on source only).",
                   "tab:cross", tdir)

    # ---- Table S1: pitfalls
    pt = pitfall_frame(df)
    if len(pt):
        t = pt.groupby(["dataset", "condition", "model"]).macro_f1.agg(["mean", "std"]).reset_index()
        t["v"] = t["mean"].map("{:.3f}".format) + " ± " + t["std"].fillna(0).map("{:.3f}".format)
        piv = t.pivot_table(index=["dataset", "model"], columns="condition", values="v", aggfunc="first")
        piv = piv[[c for c in PITFALL_ORDER if c in piv.columns]].reset_index()
        piv["dataset"] = piv["dataset"].map(disp)
        piv = piv.rename(columns={"dataset": "Dataset", "model": "Model"})
        save_table(piv, "tableS1_pitfalls", "Effect of evaluation pitfalls on macro-F1.", "tab:pitfalls", tdir)

    # ---- Table S5: per-class F1 of sTAB-Net (blocked CV, seed 0, pooled folds)
    rows = []
    for ds in datasets:
        Y, P, cls = pooled_predictions(store, ds)
        if Y is None:
            continue
        f1s = f1_score(Y, P.argmax(1), average=None, labels=range(len(cls)))
        rows += [{"Dataset": disp(ds), "Class": cls_name(ds, c), "F1": f"{v:.3f}"} for c, v in zip(cls, f1s)]
    if rows:
        save_table(pd.DataFrame(rows), "tableS5_per_class", "Per-class F1 of sTAB-Net (blocked CV).",
                   "tab:perclass", tdir)


PITFALL_ORDER = ["Original pipeline", "Clean + random split", "Clean + blocked CV", "Clean + temporal split"]


def pitfall_frame(df):
    keep = df.model.isin(["sTAB-Net", "RandomForest"])
    a = df[(df.experiment == "pitfall") & keep].assign(condition=PITFALL_ORDER[0])
    m = df[(df.experiment == "main") & keep]
    b = m[m.protocol == "random"].assign(condition=PITFALL_ORDER[1])
    c = m[m.protocol == "blocked_cv"].assign(condition=PITFALL_ORDER[2])
    d = m[m.protocol == "temporal"].assign(condition=PITFALL_ORDER[3])
    return pd.concat([a, b, c, d], ignore_index=True)


def pooled_predictions(store, ds):
    fs = sorted(glob.glob(os.path.join(store.raw, f"{art(ds)}_stab_fold*_{store.profile}.npz")))
    if not fs:
        return None, None, None
    z = [np.load(f, allow_pickle=True) for f in fs]
    return np.concatenate([a["y"] for a in z]), np.concatenate([a["proba"] for a in z]), list(z[0]["classes"])


# =============================================================================================
# 6. FIGURES (SVG). Palette: validated categorical slots (blue, orange, aqua) + one-hue blue ramp
# =============================================================================================
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
LINE8 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def mpl_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "svg.fonttype": "none", "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
        "axes.titlesize": 9, "axes.titleweight": "bold", "lines.linewidth": 2})
    return plt


def fig_pitfalls(df, fdir, plt):
    pt = pitfall_frame(df)
    if pt.empty:
        return
    dss = [d for d in DATASETS if d in set(pt.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(2.1 * len(dss) + 0.6, 2.9), sharey=True, squeeze=False)
    labels = ["Original\npipeline", "Random", "Blocked\nCV", "Temporal"]   # last three: clean features
    for ax, ds in zip(axes[0], dss):
        d = pt[pt.dataset == ds]
        for k, (m, col, mk) in enumerate([("RandomForest", BLUE, "o"), ("sTAB-Net", ORANGE, "s")]):
            g = d[d.model == m].groupby("condition").macro_f1.agg(["mean", "std"]).reindex(PITFALL_ORDER)
            x = np.arange(4) + (k - 0.5) * 0.22
            ax.errorbar(x, g["mean"], yerr=g["std"].fillna(0), fmt=mk, ms=6, color=col, ecolor=col,
                        elinewidth=1.2, capsize=0, mec="white", mew=1.2, label=m, zorder=3)
        C = d.n_classes.dropna().iloc[0] if d.n_classes.notna().any() else None
        if C:
            ax.axhline(1 / C, color=TEXT2, lw=1, ls=(0, (3, 3)), zorder=1)
            ax.text(-0.45, 1 / C - 0.05, "chance", color=TEXT2, fontsize=7, ha="left")
        ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(disp(ds)); ax.set_ylim(0, 1.05); ax.set_xlim(-0.5, 3.5)
    axes[0][0].set_ylabel("Macro-F1")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7.5, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(os.path.join(fdir, "fig3_pitfalls.svg")); plt.close(fig)


def fig_confusion(store, fdir, plt):
    """sTAB-Net confusion matrices, 2 x 2 grid, row-normalised %, all blocked-CV test folds pooled."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", SEQ)
    dss = [d for d in DATASETS if pooled_predictions(store, d)[0] is not None]
    if not dss:
        return
    ncol = {1: 1, 2: 2, 3: 3}.get(len(dss), 2)
    nrow = int(np.ceil(len(dss) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.5 * nrow), squeeze=False)
    pref = ["Normal", "TCP", "SYN", "SYN-LowRate", "UDP", "ICMP", "DoS", "DDoS", "Probe"]
    for k, ds in enumerate(dss):
        ax = axes[k // ncol][k % ncol]
        Y, P, cls = pooled_predictions(store, ds)
        cm = confusion_matrix(Y, P.argmax(1), labels=range(len(cls)))
        names = [cls_name(ds, c) for c in cls]
        order = sorted(range(len(cls)), key=lambda i: pref.index(names[i]) if names[i] in pref else 99)
        cm = cm[np.ix_(order, order)]; names = [names[i] for i in order]
        cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        cell_fs = 11 if len(cls) <= 5 else 8.5
        for i, j in product(range(len(cls)), range(len(cls))):
            ax.text(j, i, f"{100 * cmn[i, j]:.0f}", ha="center", va="center", fontsize=cell_fs,
                    color="white" if cmn[i, j] > 0.55 else TEXT)
        ax.set_xticks(range(len(cls))); ax.set_yticks(range(len(cls)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=10)
        ax.set_yticklabels(names, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=10.5)
        if k % ncol == 0:
            ax.set_ylabel("True", fontsize=10.5)
        ax.set_title(disp(ds), fontsize=12)
        ax.grid(False); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for k in range(len(dss), nrow * ncol):
        axes[k // ncol][k % ncol].axis("off")
    fig.tight_layout(w_pad=2.0, h_pad=2.0)
    fig.savefig(os.path.join(fdir, "fig4_confusion_matrices.svg")); plt.close(fig)


def fig_efficiency(df, fdir, plt):
    bcv = df[(df.experiment == "main") & (df.protocol == "blocked_cv")]
    core = [m for m in bcv.model.unique() if m not in ABLATIONS]
    rows = []
    for m in core:
        d = bcv[bcv.model == m]
        e = d[(d.dataset == EFFICIENCY_REF)]
        if "cpu_latency_ms" not in e or e.cpu_latency_ms.dropna().empty:
            continue
        rows.append(dict(model=m, lat=e.cpu_latency_ms.dropna().iloc[0],
                         f1=d.groupby("dataset").macro_f1.mean().mean(), fam=d.family.iloc[0]))
    if not rows:
        return
    r = pd.DataFrame(rows)
    colors = {"attention": BLUE, "mlp": ORANGE, "tree/linear": AQUA}
    markers = {"attention": "o", "mlp": "s", "tree/linear": "^"}
    names = {"attention": "Attention-based", "mlp": "MLP-based", "tree/linear": "Tree / linear"}
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    for fam in ["attention", "mlp", "tree/linear"]:
        g = r[r.fam == fam]
        if len(g):
            ax.scatter(g.lat, g.f1, s=55, c=colors[fam], marker=markers[fam],
                       edgecolors="white", linewidths=1.5, label=names[fam], zorder=3)
    ax.set_xscale("log"); ax.grid(True, axis="both")
    lo, hi = r.lat.min(), r.lat.max(); ax.set_xlim(lo / 2, hi * 4)
    pad = max(0.02, 0.08 * (r.f1.max() - r.f1.min())); ax.set_ylim(r.f1.min() - 3 * pad, r.f1.max() + 2 * pad)
    fig.canvas.draw(); rend = fig.canvas.get_renderer()
    taken = [ax.transData.transform((q.lat, q.f1)) for _, q in r.iterrows()]
    taken = [(x - 6, y - 6, x + 6, y + 6) for x, y in taken]
    offsets = [(6, 3, "left"), (6, -10, "left"), (-6, 3, "right"), (-6, -10, "right"),
               (6, 12, "left"), (6, -19, "left"), (-6, 12, "right"), (-6, -19, "right"), (0, 16, "center")]
    for _, q in r.sort_values("f1", ascending=False).iterrows():
        for dx, dy, ha in offsets:
            t = ax.annotate(q.model, (q.lat, q.f1), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6.8, color=TEXT, ha=ha)
            bb = t.get_window_extent(rend).expanded(1.05, 1.15)
            box = (bb.x0, bb.y0, bb.x1, bb.y1)
            if not any(box[0] < o[2] and box[2] > o[0] and box[1] < o[3] and box[3] > o[1] for o in taken):
                taken.append(box); break
            t.remove()
        else:
            ax.annotate(q.model, (q.lat, q.f1), xytext=(6, 3), textcoords="offset points", fontsize=6.8, color=TEXT)
    ax.set_xlabel(f"CPU latency per sample, ms (log scale; {disp(EFFICIENCY_REF)})")
    ax.set_ylabel("Mean macro-F1 (blocked CV, all datasets)")
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "fig5_efficiency.svg")); plt.close(fig)


def fig_roc(store, fdir, plt):
    dss = [d for d in DATASETS if pooled_predictions(store, d)[0] is not None]
    if not dss:
        return
    fig, axes = plt.subplots(1, len(dss), figsize=(2.6 * len(dss), 2.8), squeeze=False, sharey=True)
    for ax, ds in zip(axes[0], dss):
        Y, P, cls = pooled_predictions(store, ds)
        Yb = label_binarize(Y, classes=range(len(cls)))
        if Yb.shape[1] == 1:
            Yb = np.c_[1 - Yb, Yb]
        for k, c in enumerate(cls[:8]):
            if Yb[:, k].sum() == 0:
                continue
            fpr, tpr, _ = roc_curve(Yb[:, k], P[:, k])
            ax.plot(fpr, tpr, color=LINE8[k], lw=1.6, label=f"{cls_name(ds, c)} ({auc(fpr, tpr):.3f})")
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=(0, (3, 3)))
        ax.set_title(disp(ds)); ax.set_xlabel("False positive rate"); ax.grid(True, axis="both")
        ax.legend(fontsize=6, loc="lower right", title="class (AUC)", title_fontsize=6)
    axes[0][0].set_ylabel("True positive rate")
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "figS1_roc.svg")); plt.close(fig)


def fig_training(store, fdir, plt):
    items = []
    for ds in DATASETS:
        fs = sorted(glob.glob(os.path.join(store.raw, f"{art(ds)}_stab_fold*_{store.profile}.npz")))
        if fs:
            items.append((ds, np.load(fs[0], allow_pickle=True)))
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(2.5 * len(items), 2.5), squeeze=False)
    for ax, (ds, z) in zip(axes[0], items):
        e = np.arange(1, len(z["hist_train"]) + 1)
        ax.plot(e, z["hist_train"], color=BLUE, label="train")
        ax.plot(e, z["hist_val"], color=ORANGE, label="validation")
        ax.set_title(disp(ds)); ax.set_xlabel("Epoch")
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0][0].set_ylabel("Cross-entropy"); axes[0][0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "figS2_training_curves.svg")); plt.close(fig)


def fig_fold_scores(df, fdir, plt):
    bcv = df[(df.experiment == "main") & (df.protocol == "blocked_cv") & ~df.model.isin(list(ABLATIONS))]
    if bcv.empty:
        return
    dss = [d for d in DATASETS if d in set(bcv.dataset)]
    order = bcv.groupby("model").macro_f1.mean().sort_values().index.tolist()
    fig, axes = plt.subplots(1, len(dss), figsize=(2.2 * len(dss) + 1.2, 0.28 * len(order) + 1.0),
                             sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], dss):
        d = bcv[bcv.dataset == ds]
        for i, m in enumerate(order):
            v = d[d.model == m].macro_f1.values
            ax.scatter(v, np.full(len(v), i) + np.random.uniform(-0.12, 0.12, len(v)), s=14,
                       color=ORANGE if m == "sTAB-Net" else BLUE, alpha=0.75, edgecolors="none", zorder=3)
            if len(v):
                ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=TEXT, lw=1.6, zorder=4)
        ax.set_title(disp(ds)); ax.set_xlabel("Macro-F1"); ax.grid(True, axis="x"); ax.grid(False, axis="y")
    axes[0][0].set_yticks(range(len(order))); axes[0][0].set_yticklabels(order, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "figS3_fold_scores.svg")); plt.close(fig)


def fig_ablation(df, fdir, plt):
    bcv = df[(df.experiment == "main") & (df.protocol == "blocked_cv")]
    names = ["sTAB-Net"] + list(ABLATIONS)
    d = bcv[bcv.model.isin(names)]
    if d.model.nunique() < 2:
        return
    dss = [x for x in DATASETS if x in set(d.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(2.2 * len(dss) + 1.6, 2.4), sharey=True, squeeze=False)
    for ax, ds in zip(axes[0], dss):
        g = d[d.dataset == ds].groupby("model").macro_f1.agg(["mean", "std"]).reindex(names[::-1])
        y = np.arange(len(g))
        ref = g.loc["sTAB-Net", "mean"]
        ax.axvline(ref, color=GRID, lw=1.2, zorder=1)
        for yi, (n, r) in zip(y, g.iterrows()):
            col = ORANGE if n == "sTAB-Net" else BLUE
            ax.errorbar(r["mean"], yi, xerr=0 if np.isnan(r["std"]) else r["std"], fmt="s" if n == "sTAB-Net" else "o",
                        ms=6, color=col, ecolor=col, elinewidth=1.2, mec="white", mew=1.2, zorder=3)
        lo = (g["mean"] - g["std"].fillna(0)).min(); hi = (g["mean"] + g["std"].fillna(0)).max()
        pad = 0.05 * (hi - lo + 1e-6)
        ax.set_xlim(max(0, lo - pad), min(1.0, hi + pad))
        ax.set_title(disp(ds)); ax.set_xlabel("Macro-F1"); ax.grid(True, axis="x"); ax.grid(False, axis="y")
    axes[0][0].set_yticks(np.arange(len(names))); axes[0][0].set_yticklabels(names[::-1], fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fdir, "figS4_ablation.svg")); plt.close(fig)


def report(store):
    global EFFICIENCY_REF
    df = store.df.copy()
    if len(df):
        if "data_version" not in df:
            df["data_version"] = "v1"
        cur = df.apply(lambda r: r["experiment"] == "cross" or
                       (r["dataset"] in DATASETS and str(r["data_version"]) == ver(r["dataset"])), axis=1)
        df = df[cur]
    if df.empty:
        print("No results yet."); return
    full = df.copy()
    df = df[~df.model.isin(CLASSICAL_NAMES) | (df.fit == CLASSICAL_FIT)].copy()
    if "cpu_latency_ms" in full:                             # latency does not depend on the data budget
        k = ["experiment", "dataset", "protocol", "fold", "seed", "model"]
        eff = full[full.cpu_latency_ms.notna()].drop_duplicates(k).set_index(k)
        for c in ("cpu_latency_ms", "cpu_throughput_per_s"):
            if c in eff:
                miss = df[c].isna() & df.model.isin(CLASSICAL_NAMES)
                df.loc[miss, c] = [eff[c].get(tuple(r), np.nan) for r in df.loc[miss, k].values]
    if EFFICIENCY_REF not in set(df.dataset):                 # fall back to first available dataset
        EFFICIENCY_REF = next(d for d in DATASETS if d in set(df.dataset))
    full.to_csv(store.path, index=False)                     # keep the MERGED raw results (both budgets) in the zip
    tdir, fdir = os.path.join(OUT_DIR, "tables"), os.path.join(OUT_DIR, "figures")
    os.makedirs(tdir, exist_ok=True); os.makedirs(fdir, exist_ok=True)
    build_tables(df, store, tdir)
    cmp_ = full[(full.experiment == "main") & full.model.isin(CLASSICAL_NAMES)]
    if cmp_.fit.nunique() > 1:                               # data-budget comparison (supplementary)
        t = cmp_.groupby(["protocol", "dataset", "model", "fit"]).macro_f1.mean().unstack("fit").reset_index()
        t["dataset"] = t.dataset.map(disp)
        t.round(3).to_csv(os.path.join(tdir, "tableS_data_budget.csv"), index=False)
    plt = mpl_setup()
    for f in (lambda: fig_pitfalls(df, fdir, plt), lambda: fig_confusion(store, fdir, plt),
              lambda: fig_efficiency(df, fdir, plt), lambda: fig_roc(store, fdir, plt),
              lambda: fig_training(store, fdir, plt), lambda: fig_fold_scores(df, fdir, plt),
              lambda: fig_ablation(df, fdir, plt)):
        try:
            f()
        except Exception as e:
            print(f"  ! figure failed: {e}")
    with zipfile.ZipFile(os.path.join(OUT_DIR, "results.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(OUT_DIR):
            for f in files:
                if not f.endswith(".zip"):
                    p = os.path.join(root, f); z.write(p, os.path.relpath(p, OUT_DIR))
    print(f"\nTables : {sorted(os.listdir(tdir))}\nFigures: {sorted(os.listdir(fdir))}")
    t4 = os.path.join(tdir, "table4_main_results.csv")
    if os.path.exists(t4):
        print("\nTable 4 (macro-F1, blocked CV):\n", pd.read_csv(t4).to_string(index=False))


# =============================================================================================
def main():
    global CLASSICAL_FIT
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=list(PROFILES))
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--skip-pitfalls", action="store_true")
    ap.add_argument("--skip-cross", action="store_true")
    ap.add_argument("--skip-dedup", action="store_true")
    ap.add_argument("--skip-budget", action="store_true", default=True)
    ap.add_argument("--classical-fit", default=CLASSICAL_FIT, choices=["train", "train+val"])
    a = ap.parse_args()
    CLASSICAL_FIT = a.classical_fit
    prof = PROFILES[a.profile]
    print(f"device={DEVICE} profile={a.profile} nn_preproc={NN_PREPROC} datasets={a.datasets}")
    store = Store(OUT_DIR, f"{a.profile}-{NN_PREPROC}")
    if not a.report_only:
        for name in a.datasets:
            run_dataset(name, prof, store, "main")
            if not a.skip_pitfalls:
                run_dataset(name, prof, store, "pitfall")
            if not a.skip_dedup:
                run_dataset(name, prof, store, "dedup")
            if not a.skip_budget:
                run_dataset(name, prof, store, "budget")
        if not a.skip_cross:
            run_cross_domain(prof, store)
    report(store)


if __name__ == "__main__":
    main()
