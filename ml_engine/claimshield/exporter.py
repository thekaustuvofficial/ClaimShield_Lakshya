"""
claimshield/exporter.py
───────────────────────
Run this ONCE at the end of your training notebook to package all
in-memory notebook variables into a deployable ClaimShieldEngine.

Paste and run in notebook
-------------------------
import sys
sys.path.insert(0, "/path/to/claimshield_sdk")  # adjust path

from claimshield.exporter import export_from_notebook
engine = export_from_notebook(
    beh_model       = beh_model,
    clm_model       = clm_model,
    meta_model      = meta_model,
    scaler_beh      = scaler_beh,
    scaler_clm      = scaler_clm,
    scaler_meta     = scaler_meta,
    label_encoders  = _label_encoders,
    col_defaults    = _col_defaults,
    all_behavioral  = ALL_BEHAVIORAL,
    all_claim       = ALL_CLAIM,
    meta_feature_names = META_FEATURE_NAMES,
    meta_raw_cols   = META_RAW,
    model_dir       = "models/",
)
print("Engine ready:", engine.predict({}))
"""

from __future__ import annotations
from pathlib import Path

from .engine import ClaimShieldEngine


def export_from_notebook(
    beh_model,
    clm_model,
    meta_model,
    scaler_beh,
    scaler_clm,
    scaler_meta,
    label_encoders: dict,
    col_defaults: dict,
    all_behavioral: list,
    all_claim: list,
    meta_feature_names: list,
    meta_raw_cols: list,
    model_dir: str | Path = "models/",
) -> ClaimShieldEngine:
    """
    Package all in-memory notebook objects into a ClaimShieldEngine
    and persist to disk.

    All parameters map 1-to-1 to variables in the training notebook:
      beh_model         ← beh_model
      clm_model         ← clm_model
      meta_model        ← meta_model
      scaler_beh        ← scaler_beh
      scaler_clm        ← scaler_clm
      scaler_meta       ← scaler_meta
      label_encoders    ← _label_encoders
      col_defaults      ← _col_defaults
      all_behavioral    ← ALL_BEHAVIORAL
      all_claim         ← ALL_CLAIM
      meta_feature_names← META_FEATURE_NAMES
      meta_raw_cols     ← META_RAW
    """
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
        meta_feature_names=meta_feature_names,
        meta_raw_cols=meta_raw_cols,
    )
    engine.save(model_dir)
    print(f"✅ ClaimShieldEngine exported to {model_dir}")
    print("   Load it anywhere with: ClaimShieldEngine.load('models/')")
    return engine
