"""
claimshield/trainer.py
──────────────────────
Trains all four ClaimShield model stages from a CSV and exports a
ClaimShieldEngine ready for production use.

Typical usage
-------------
from claimshield.trainer import train_and_export

engine = train_and_export(
    csv_path="claimshield_final_dataset.csv",
    model_dir="models/",
)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    _USE_LGB = True
except ImportError:
    _USE_LGB = False

from .engine import (
    ClaimShieldEngine,
    BEHAVIORAL_NUM, BEHAVIORAL_CAT,
    CLAIM_CAT, CLAIM_NUM,
    DROP_COLS, META_RAW_COLS,
)

RANDOM_STATE = 42
TEST_SIZE    = 0.2


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _make_gbm(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8):
    if _USE_LGB:
        return lgb.LGBMClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=learning_rate, subsample=subsample,
            class_weight="balanced", random_state=RANDOM_STATE, verbose=-1,
        )
    return GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, subsample=subsample,
        random_state=RANDOM_STATE,
    )


def _compute_consistency_score(df: pd.DataFrame, seed: int = RANDOM_STATE) -> np.ndarray:
    score = np.ones(len(df))
    if "claim_to_balance_ratio" in df.columns:
        score -= 0.25 * (df["claim_to_balance_ratio"].clip(0, 20) / 20.0)
    if "incident_hour_of_the_day" in df.columns:
        night = (df["incident_hour_of_the_day"] >= 22) | (df["incident_hour_of_the_day"] <= 5)
        score -= 0.15 * night.astype(float)
    if "multi_device_flag" in df.columns:
        score -= 0.20 * df["multi_device_flag"].astype(float)
    if "spend_spike_ratio" in df.columns:
        score -= 0.20 * (df["spend_spike_ratio"].clip(0, 10) / 10.0)
    rng = np.random.default_rng(seed)
    score += rng.normal(0, 0.02, size=len(df))
    return np.clip(score, 0.0, 1.0)


def _preprocess(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """
    Clean, impute, label-encode.

    Returns
    -------
    df_proc        : processed DataFrame
    label_encoders : dict[col → LabelEncoder]
    col_defaults   : dict[col → median or mode]
    """
    df = df_raw.copy()
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    if "fraud_reported" in df.columns:
        df["fraud_reported"] = df["fraud_reported"].map({"Y": 1, "N": 0})

    cat_cols = df.select_dtypes(include="object").columns.tolist()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    df[cat_cols] = df[cat_cols].fillna("UNKNOWN")
    for c in num_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())

    label_encoders: dict = {}
    for c in cat_cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        label_encoders[c] = le

    col_defaults: dict = {}
    for col in df.columns:
        if col == "fraud_reported":
            continue
        if df[col].dtype == object:
            col_defaults[col] = df[col].mode()[0]
        else:
            col_defaults[col] = float(df[col].median())

    return df, label_encoders, col_defaults


# ─── Public API ───────────────────────────────────────────────────────────────

def train_and_export(
    csv_path: str | Path,
    model_dir: str | Path = "models/",
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> ClaimShieldEngine:
    """
    Train all ClaimShield models from a CSV and return a ready engine.

    Parameters
    ----------
    csv_path     : path to claimshield_final_dataset.csv
    model_dir    : where to save artefacts (created if missing)
    test_size    : fraction held out for validation
    random_state : reproducibility seed
    verbose      : print progress

    Returns
    -------
    ClaimShieldEngine  — fully trained, saved, and ready for inference
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    # ── Load ──────────────────────────────────────────────────────────────────
    df_raw = pd.read_csv(csv_path)
    if verbose:
        print(f"Loaded {len(df_raw):,} rows × {len(df_raw.columns)} columns from {csv_path.name}")

    # ── Preprocess ────────────────────────────────────────────────────────────
    df, label_encoders, col_defaults = _preprocess(df_raw)

    y = df["fraud_reported"]
    idx_train, idx_test = train_test_split(
        df.index, test_size=test_size, random_state=random_state, stratify=y,
    )
    df_train = df.loc[idx_train].reset_index(drop=True)
    df_test  = df.loc[idx_test].reset_index(drop=True)
    y_train  = df_train["fraud_reported"]

    if verbose:
        print(f"Train: {len(df_train):,}  Test: {len(df_test):,}")

    # ── Feature lists (intersect with actual columns) ─────────────────────────
    all_behavioral   = [c for c in BEHAVIORAL_NUM + BEHAVIORAL_CAT if c in df.columns]
    all_claim        = [c for c in CLAIM_CAT + CLAIM_NUM            if c in df.columns]
    meta_raw_cols    = [c for c in META_RAW_COLS                    if c in df.columns]
    meta_feat_names  = ["consistency_score", "behavior_risk_score", "claim_risk_score"] + meta_raw_cols

    # ── Consistency scores ────────────────────────────────────────────────────
    c_train = _compute_consistency_score(df_train, seed=random_state)

    # ── Stage 2: Behavioral model ─────────────────────────────────────────────
    scaler_beh = StandardScaler()
    X_beh_tr   = scaler_beh.fit_transform(df_train[all_behavioral].values)
    if verbose:
        print("Training behavioral risk model…")
    beh_model = _make_gbm(max_depth=4)
    beh_model.fit(X_beh_tr, y_train)
    b_train = beh_model.predict_proba(X_beh_tr)[:, 1]

    # ── Stage 3: Claim model ───────────────────────────────────────────────────
    scaler_clm = StandardScaler()
    X_clm_tr   = scaler_clm.fit_transform(df_train[all_claim].values)
    if verbose:
        print("Training claim risk model…")
    clm_model = _make_gbm(max_depth=5)
    clm_model.fit(X_clm_tr, y_train)
    cl_train = clm_model.predict_proba(X_clm_tr)[:, 1]

    # ── Stage 4: Meta-model ────────────────────────────────────────────────────
    raw_meta_tr = df_train[meta_raw_cols].values
    X_meta_raw  = np.column_stack([c_train, b_train, cl_train, raw_meta_tr])
    scaler_meta = StandardScaler()
    X_meta_tr   = scaler_meta.fit_transform(X_meta_raw)
    if verbose:
        print("Training meta-model…")
    meta_model = LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=random_state,
    )
    meta_model.fit(X_meta_tr, y_train)

    if verbose:
        # Quick validation AUC
        from sklearn.metrics import roc_auc_score
        c_test  = _compute_consistency_score(df_test, seed=random_state)
        X_beh_t = scaler_beh.transform(df_test[all_behavioral].values)
        X_clm_t = scaler_clm.transform(df_test[all_claim].values)
        b_test  = beh_model.predict_proba(X_beh_t)[:, 1]
        cl_test = clm_model.predict_proba(X_clm_t)[:, 1]
        raw_t   = df_test[meta_raw_cols].values
        X_mt    = scaler_meta.transform(np.column_stack([c_test, b_test, cl_test, raw_t]))
        y_test  = df_test["fraud_reported"]
        auc = roc_auc_score(y_test, meta_model.predict_proba(X_mt)[:, 1])
        print(f"✅ Meta-model validation ROC-AUC: {auc:.4f}")

    # ── Assemble + save ───────────────────────────────────────────────────────
    engine = ClaimShieldEngine(
        beh_model=beh_model,
        clm_model=clm_model,
        meta_model=meta_model,
        scaler_beh=scaler_beh,
        scaler_clm=scaler_clm,
        scaler_meta=scaler_meta,
        label_encoders=label_encoders,
        col_defaults=col_defaults,
        all_behavioral=all_behavioral,
        all_claim=all_claim,
        meta_feature_names=meta_feat_names,
        meta_raw_cols=meta_raw_cols,
    )
    engine.save(model_dir)
    return engine
