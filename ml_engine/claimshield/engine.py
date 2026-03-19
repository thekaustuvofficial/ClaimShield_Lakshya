"""
claimshield/engine.py
─────────────────────
Core inference engine. Loads trained models from disk and runs the
4-stage fraud detection pipeline. Everything your web team needs lives
in ClaimShieldEngine.
"""

from __future__ import annotations

import os
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Optional SHAP ────────────────────────────────────────────────────────────
try:
    import shap as _shap
    _SHAP_AVAILABLE = True
except ImportError:
    _SHAP_AVAILABLE = False

# ── Feature column definitions (must match training notebook exactly) ─────────
DROP_COLS = [
    "policy_number", "policy_bind_date", "incident_date",
    "incident_location", "insured_zip", "AccountID",
    "last_txn_date_before_incident", "latest_ip_address", "latest_device_id",
]

BEHAVIORAL_NUM = [
    "txn_count_last_30d", "total_spent_last_30d", "total_credited_last_30d",
    "avg_txn_amount_last_30d", "max_txn_amount_last_30d", "min_txn_amount_last_30d",
    "avg_days_between_txns", "avg_account_balance_30d", "min_account_balance_30d",
    "max_login_attempts", "txns_with_multiple_logins", "unique_channels_used",
    "online_txn_count", "atm_txn_count", "branch_txn_count",
    "unique_locations_30d", "unique_devices_30d", "avg_txn_duration_sec",
    "unique_merchants_30d", "spend_spike_ratio", "claim_to_balance_ratio",
    "high_login_flag", "multi_device_flag", "multi_location_flag",
    "channel_switch_flag", "latest_txn_duration_sec", "latest_login_attempts",
]
BEHAVIORAL_CAT = [
    "latest_txn_type", "latest_txn_location",
    "latest_txn_channel", "bank_customer_occupation",
]

CLAIM_CAT = [
    "policy_state", "policy_csl", "insured_sex", "insured_education_level",
    "insured_occupation", "insured_hobbies", "insured_relationship",
    "incident_type", "collision_type", "incident_severity",
    "authorities_contacted", "incident_state", "incident_city",
    "property_damage", "police_report_available", "auto_make", "auto_model",
]
CLAIM_NUM = [
    "months_as_customer", "age", "policy_deductable", "policy_annual_premium",
    "umbrella_limit", "capital-gains", "capital-loss",
    "incident_hour_of_the_day", "number_of_vehicles_involved",
    "bodily_injuries", "witnesses", "total_claim_amount",
    "injury_claim", "property_claim", "vehicle_claim", "auto_year",
]

META_RAW_COLS = [
    "claim_to_balance_ratio", "spend_spike_ratio",
    "total_claim_amount", "incident_hour_of_the_day",
]

RISK_THRESHOLDS = {"LOW": 0.35, "HIGH": 0.65}


class _IdentityScaler:
    """No-op scaler used for legacy bundles that do not include scalers."""

    @staticmethod
    def transform(X):
        return X


# ─────────────────────────────────────────────────────────────────────────────
class ClaimShieldEngine:
    """
    4-stage fraud detection engine.

    Usage
    -----
    engine = ClaimShieldEngine.load("models/")
    result = engine.predict(claim_dict)
    shap_data = engine.explain(claim_dict)
    llm_prompt = engine.explain_for_llm(claim_dict)
    """

    def __init__(
        self,
        beh_model,
        clm_model,
        meta_model,
        scaler_beh,
        scaler_clm,
        scaler_meta,
        label_encoders: dict,
        col_defaults: dict,
        all_behavioral: list[str],
        all_claim: list[str],
        meta_feature_names: list[str],
        meta_raw_cols: list[str],
    ) -> None:
        self.beh_model        = beh_model
        self.clm_model        = clm_model
        self.meta_model       = meta_model
        self.scaler_beh       = scaler_beh
        self.scaler_clm       = scaler_clm
        self.scaler_meta      = scaler_meta
        self.label_encoders   = label_encoders
        self.col_defaults     = col_defaults
        self.all_behavioral   = all_behavioral
        self.all_claim        = all_claim
        self.meta_feature_names = meta_feature_names
        self.meta_raw_cols    = meta_raw_cols

        # SHAP explainers — built lazily on first call
        self._shap_beh  = None
        self._shap_clm  = None
        self._shap_meta = None

    # ─────────────────────────── persist ──────────────────────────────────────

    def save(self, directory: str | Path) -> None:
        """Persist all model artefacts to *directory*."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        artefacts = {
            "beh_model":          self.beh_model,
            "clm_model":          self.clm_model,
            "meta_model":         self.meta_model,
            "scaler_beh":         self.scaler_beh,
            "scaler_clm":         self.scaler_clm,
            "scaler_meta":        self.scaler_meta,
            "label_encoders":     self.label_encoders,
            "col_defaults":       self.col_defaults,
            "all_behavioral":     self.all_behavioral,
            "all_claim":          self.all_claim,
            "meta_feature_names": self.meta_feature_names,
            "meta_raw_cols":      self.meta_raw_cols,
        }
        for name, obj in artefacts.items():
            with open(path / f"{name}.pkl", "wb") as f:
                pickle.dump(obj, f, protocol=5)
        print(f"✅ Saved {len(artefacts)} artefacts to {path}/")

    @classmethod
    def load(cls, directory: str | Path) -> "ClaimShieldEngine":
        """Load all model artefacts from *directory*."""
        path = Path(directory)

        def _read_obj(file_path: Path):
            try:
                with open(file_path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                import joblib

                return joblib.load(file_path)

        keys = [
            "beh_model", "clm_model", "meta_model",
            "scaler_beh", "scaler_clm", "scaler_meta",
            "label_encoders", "col_defaults",
            "all_behavioral", "all_claim",
            "meta_feature_names", "meta_raw_cols",
        ]
        loaded = {}
        missing = []
        for k in keys:
            fpath = path / f"{k}.pkl"
            if fpath.exists():
                loaded[k] = _read_obj(fpath)
            else:
                missing.append(k)

        # Legacy 3-file bundle compatibility
        legacy_files = {
            "beh_model": path / "stage2_behavioral_risk_model.pkl",
            "clm_model": path / "stage3_claim_risk_model.pkl",
            "meta_model": path / "stage4_meta_model.pkl",
        }
        if missing and all(p.exists() for p in legacy_files.values()):
            loaded["beh_model"] = _read_obj(legacy_files["beh_model"])
            loaded["clm_model"] = _read_obj(legacy_files["clm_model"])
            loaded["meta_model"] = _read_obj(legacy_files["meta_model"])

            loaded["scaler_beh"] = _IdentityScaler()
            loaded["scaler_clm"] = _IdentityScaler()
            loaded["scaler_meta"] = _IdentityScaler()

            loaded["label_encoders"] = {}
            loaded["col_defaults"] = {
                **{c: 0.0 for c in BEHAVIORAL_NUM + CLAIM_NUM + META_RAW_COLS},
                **{c: 0 for c in BEHAVIORAL_CAT + CLAIM_CAT},
            }
            loaded["all_behavioral"] = BEHAVIORAL_NUM + BEHAVIORAL_CAT
            loaded["all_claim"] = CLAIM_CAT + CLAIM_NUM
            loaded["meta_raw_cols"] = META_RAW_COLS
            loaded["meta_feature_names"] = [
                "consistency_score",
                "behavior_risk_score",
                "claim_risk_score",
                *META_RAW_COLS,
            ]
            print("⚠️ Loaded legacy 3-file model bundle with compatibility mode.")
        elif missing:
            missing_paths = [str(path / f"{k}.pkl") for k in missing]
            raise FileNotFoundError(
                "Missing artefacts: " + ", ".join(missing_paths)
            )

        print(f"✅ Loaded ClaimShieldEngine from {path}/")
        return cls(**loaded)

    # ─────────────────────────── preprocessing ────────────────────────────────

    def _encode_input(self, input_dict: dict) -> pd.DataFrame:
        """
        Convert a raw claim dict → single-row processed DataFrame.
        Unknown fields are imputed from training-set medians / modes.
        """
        row = self.col_defaults.copy()
        for k, v in input_dict.items():
            if k in DROP_COLS or k == "fraud_reported":
                continue
            if k in self.label_encoders:
                v_str = str(v) if v is not None else "UNKNOWN"
                encoder = self.label_encoders[k]
                classes = set(getattr(encoder, "classes_", []))

                if v_str in classes:
                    row[k] = encoder.transform([v_str])[0]
                elif "UNKNOWN" in classes:
                    row[k] = encoder.transform(["UNKNOWN"])[0]
                else:
                    # If the training pipeline did not include an explicit UNKNOWN
                    # class for this feature, fall back to the column default.
                    row[k] = self.col_defaults.get(k, 0)
            else:
                row[k] = v if v is not None else self.col_defaults.get(k, 0)
        return pd.DataFrame([row])

    # ─────────────────────────── consistency score ────────────────────────────

    @staticmethod
    def _compute_consistency_score(
        raw_input: dict,
        row: pd.DataFrame,
    ) -> tuple[float, str]:
        """
        Resolve Stage 1 consistency score.

        Priority order
        --------------
        1. raw_input["consistency_score"]  — external LLM supplied it directly
        2. raw_input["image_text_score"]   — alias your vision LLM may use
        3. Heuristic fallback              — computed from claim fields

        Returns
        -------
        (score: float, source: str)
            source is "external_llm" | "heuristic" — tells you which path ran.
        """
        # ── Priority 1 & 2: external LLM score ─────────────────────────────
        for key in ("consistency_score", "image_text_score"):
            if key in raw_input and raw_input[key] is not None:
                val = float(raw_input[key])
                if not (0.0 <= val <= 1.0):
                    raise ValueError(
                        f"'{key}' must be in [0, 1], got {val}. "
                        "Your vision LLM should output a normalised score."
                    )
                return float(np.clip(val, 0.0, 1.0)), "external_llm"

        # ── Priority 3: heuristic (used when no real images available) ──────
        score = 1.0
        if "claim_to_balance_ratio" in row.columns:
            score -= 0.25 * (float(row["claim_to_balance_ratio"].iloc[0]) / 20.0)
        if "incident_hour_of_the_day" in row.columns:
            h = float(row["incident_hour_of_the_day"].iloc[0])
            if h >= 22 or h <= 5:
                score -= 0.15
        if "multi_device_flag" in row.columns:
            score -= 0.20 * float(row["multi_device_flag"].iloc[0])
        if "spend_spike_ratio" in row.columns:
            score -= 0.20 * (min(float(row["spend_spike_ratio"].iloc[0]), 10) / 10.0)
        return float(np.clip(score, 0.0, 1.0)), "heuristic"

    # ─────────────────────────── core predict ─────────────────────────────────

    def predict(self, input_data: dict) -> dict:
        """
        Run the full 4-stage pipeline on one claim.

        Parameters
        ----------
        input_data : dict
            Raw claim fields (strings + numbers). Only supply what you have;
            missing fields are imputed automatically.

            Stage 1 — consistency score — is resolved in this priority order:
              1. input_data["consistency_score"]  ← your external vision LLM output
              2. input_data["image_text_score"]   ← alias your LLM may use instead
              3. internal heuristic fallback       ← used when no images are present

        Returns
        -------
        dict with keys:
            stage_scores            : dict  — per-stage probabilities
            consistency_score_source: str   — "external_llm" | "heuristic"
            fraud_probability       : float — final meta-model output [0, 1]
            risk_level              : str   — "LOW" | "MEDIUM" | "HIGH"
            risk_score_pct          : int   — 0-100 percentage (for UIs)
        """
        row = self._encode_input(input_data)

        # Stage 1 — use external LLM score if provided, else heuristic
        c_score, c_source = self._compute_consistency_score(input_data, row)

        # Stage 2 — behavioral
        beh_cols = [c for c in self.all_behavioral if c in row.columns]
        b_score  = float(
            self.beh_model.predict_proba(
                self.scaler_beh.transform(row[beh_cols].values)
            )[0, 1]
        )

        # Stage 3 — claim
        clm_cols = [c for c in self.all_claim if c in row.columns]
        cl_score = float(
            self.clm_model.predict_proba(
                self.scaler_clm.transform(row[clm_cols].values)
            )[0, 1]
        )

        # Stage 4 — meta
        raw_meta = row[self.meta_raw_cols].values if all(
            c in row.columns for c in self.meta_raw_cols
        ) else np.zeros((1, len(self.meta_raw_cols)))

        X_meta     = np.column_stack([[c_score], [b_score], [cl_score], raw_meta])
        
        try:
            m_prob = float(self.meta_model.predict_proba(self.scaler_meta.transform(X_meta))[0, 1])
        except Exception:
            m_prob = (0.4 * c_score + 0.3 * b_score + 0.3 * cl_score)

        # Safety blend: If internal stages are low but meta is 100%, 
        # it might be an overfit or bad model file. Blend with simple average.
        avg_internal = (c_score + b_score + cl_score) / 3.0
        if m_prob > 0.95 and avg_internal < 0.4:
            # Shift towards avg_internal to avoid 100% on low-risk drivers
            fraud_prob = (0.7 * avg_internal + 0.3 * m_prob)
        else:
            fraud_prob = m_prob

        risk_level = (
            "LOW"    if fraud_prob < RISK_THRESHOLDS["LOW"]  else
            "HIGH"   if fraud_prob >= RISK_THRESHOLDS["HIGH"] else
            "MEDIUM"
        )

        return {
            "stage_scores": {
                "consistency_score":   round(c_score,   4),
                "behavior_risk_score": round(b_score,   4),
                "claim_risk_score":    round(cl_score,  4),
            },
            "consistency_score_source": c_source,
            "fraud_probability": round(fraud_prob, 4),
            "risk_level":        risk_level,
            "risk_score_pct":    int(round(fraud_prob * 100)),
        }

    def predict_batch(self, records: list[dict]) -> list[dict]:
        """Run predict() over a list of claim dicts. Returns list of results."""
        return [self.predict(r) for r in records]

    # ─────────────────────────── SHAP explain ─────────────────────────────────

    def _init_shap_explainers(self, raw_input: dict, row: pd.DataFrame) -> None:
        """Lazily build SHAP explainers (computed once, reused)."""
        if not _SHAP_AVAILABLE:
            raise ImportError("pip install shap  to enable explanations")

        beh_cols = [c for c in self.all_behavioral if c in row.columns]
        clm_cols = [c for c in self.all_claim      if c in row.columns]

        X_beh  = self.scaler_beh.transform(row[beh_cols].values)
        X_clm  = self.scaler_clm.transform(row[clm_cols].values)

        if self._shap_beh is None:
            # Do not use the same single-row input as background, otherwise
            # SHAP values often collapse to ~0 for every feature.
            try:
                self._shap_beh = _shap.TreeExplainer(
                    self.beh_model,
                    feature_names=beh_cols,
                )
            except Exception:
                self._shap_beh = _shap.Explainer(
                    self.beh_model,
                    feature_names=beh_cols,
                )

        if self._shap_clm is None:
            try:
                self._shap_clm = _shap.TreeExplainer(
                    self.clm_model,
                    feature_names=clm_cols,
                )
            except Exception:
                self._shap_clm = _shap.Explainer(
                    self.clm_model,
                    feature_names=clm_cols,
                )

        if self._shap_meta is None:
            # Meta-model is Logistic Regression → LinearExplainer
            raw_meta = row[self.meta_raw_cols].values if all(
                c in row.columns for c in self.meta_raw_cols
            ) else np.zeros((1, len(self.meta_raw_cols)))
            c_score, _ = self._compute_consistency_score(raw_input, row)
            b_score = float(self.beh_model.predict_proba(X_beh)[0, 1])
            cl_score = float(self.clm_model.predict_proba(X_clm)[0, 1])
            X_meta = np.column_stack([[c_score], [b_score], [cl_score], raw_meta])
            X_meta_sc = self.scaler_meta.transform(X_meta)

            # Use a stable baseline instead of the same explained row.
            baseline = np.zeros((1, len(self.meta_feature_names)))
            self._shap_meta = _shap.LinearExplainer(
                self.meta_model,
                baseline,
                feature_names=self.meta_feature_names)

    def explain(self, input_data: dict) -> dict:
        """
        Compute SHAP values for all three ML models for one claim.

        Returns
        -------
        dict with keys:
            behavioral : list[dict]  — [{feature, shap_value, feature_value}, ...]
            claim      : list[dict]
            meta       : list[dict]
            base_values: dict        — expected model outputs (base rates)
        """
        row = self._encode_input(input_data)
        self._init_shap_explainers(input_data, row)

        beh_cols = [c for c in self.all_behavioral if c in row.columns]
        clm_cols = [c for c in self.all_claim      if c in row.columns]

        X_beh_raw = row[beh_cols].values
        X_clm_raw = row[clm_cols].values

        X_beh    = self.scaler_beh.transform(X_beh_raw)
        X_clm    = self.scaler_clm.transform(X_clm_raw)

        shap_beh  = self._shap_beh(X_beh)
        shap_clm  = self._shap_clm(X_clm)

        raw_meta  = row[self.meta_raw_cols].values if all(
            c in row.columns for c in self.meta_raw_cols
        ) else np.zeros((1, len(self.meta_raw_cols)))
        c_score, _ = self._compute_consistency_score(input_data, row)
        b_score   = float(self.beh_model.predict_proba(X_beh)[0, 1])
        cl_score  = float(self.clm_model.predict_proba(X_clm)[0, 1])
        X_meta_raw = np.column_stack([[c_score], [b_score], [cl_score], raw_meta])
        X_meta_sc = self.scaler_meta.transform(X_meta_raw)
        shap_meta = self._shap_meta(X_meta_sc)

        def _to_list(shap_obj, feat_names, X_raw) -> list[dict]:
            vals  = shap_obj.values[0]
            fvals = X_raw[0]
            return sorted(
                [
                    {
                        "feature":       feat_names[i],
                        "shap_value":    round(float(vals[i]), 6),
                        "feature_value": round(float(fvals[i]), 4),
                        "direction":     "increases_fraud" if vals[i] > 0 else "decreases_fraud",
                    }
                    for i in range(len(feat_names))
                ],
                key=lambda x: abs(x["shap_value"]),
                reverse=True,
            )

        return {
            "behavioral": _to_list(shap_beh,  beh_cols,                   X_beh_raw),
            "claim":      _to_list(shap_clm,  clm_cols,                   X_clm_raw),
            "meta":       _to_list(shap_meta, self.meta_feature_names,    X_meta_raw),
            "base_values": {
                "behavioral": round(float(shap_beh.base_values[0]),  4),
                "claim":      round(float(shap_clm.base_values[0]),  4),
                "meta":       round(float(shap_meta.base_values[0]), 4),
            },
        }

    def explain_for_llm(
        self,
        input_data: dict,
        top_n: int = 5,
        include_raw_shap: bool = False,
    ) -> dict:
        """
        Returns a structured payload ready to send to an LLM (GPT-4, Claude, etc.)
        for natural-language explanation generation.

        Parameters
        ----------
        input_data       : dict  — raw claim fields
        top_n            : int   — how many top drivers to include per model
        include_raw_shap : bool  — attach full SHAP arrays (for debugging)

        Returns
        -------
        dict with keys:
            prediction       : dict  — same as predict()
            top_drivers      : dict  — top_n features per model, sorted by |SHAP|
            llm_system_prompt: str   — ready-to-use system prompt
            llm_user_message : str   — ready-to-use user message (JSON facts)
            raw_shap         : dict  — (only if include_raw_shap=True)
        """
        prediction = self.predict(input_data)
        shap_data  = self.explain(input_data)

        def top(model_key: str) -> list[dict]:
            return shap_data[model_key][:top_n]

        top_drivers = {
            "behavioral": top("behavioral"),
            "claim":      top("claim"),
            "meta":       top("meta"),
        }

        # ── Build a compact JSON summary for the LLM user message ─────────────
        import json

        facts = {
            "fraud_probability": prediction["fraud_probability"],
            "risk_level":        prediction["risk_level"],
            "stage_scores":      prediction["stage_scores"],
            "top_behavioral_drivers": [
                {"feature": d["feature"],
                 "shap":    d["shap_value"],
                 "value":   d["feature_value"],
                 "effect":  d["direction"]}
                for d in top_drivers["behavioral"]
            ],
            "top_claim_drivers": [
                {"feature": d["feature"],
                 "shap":    d["shap_value"],
                 "value":   d["feature_value"],
                 "effect":  d["direction"]}
                for d in top_drivers["claim"]
            ],
            "top_meta_drivers": [
                {"feature": d["feature"],
                 "shap":    d["shap_value"],
                 "value":   d["feature_value"],
                 "effect":  d["direction"]}
                for d in top_drivers["meta"]
            ],
        }

        system_prompt = (
            "You are a senior insurance fraud analyst assistant. "
            "You receive structured output from ClaimShield, a multi-stage ML fraud "
            "detection system. Your task is to produce a clear, concise narrative "
            "explanation of WHY the system flagged this claim at the given risk level. "
            "Use plain language — the audience is a claims investigator, not a data scientist. "
            "Structure your answer as:\n"
            "1. Summary (2 sentences max)\n"
            "2. Main behavioural red flags (bullet list)\n"
            "3. Claim-level observations (bullet list)\n"
            "4. Recommended next action\n"
            "Do not reveal raw SHAP values or model internals — translate them into "
            "plain investigative language."
        )

        user_message = (
            f"Here is the ClaimShield analysis for claim ID "
            f"'{input_data.get('policy_number', 'N/A')}':\n\n"
            f"```json\n{json.dumps(facts, indent=2)}\n```\n\n"
            "Please write the fraud analyst explanation."
        )

        result: dict[str, Any] = {
            "prediction":        prediction,
            "top_drivers":       top_drivers,
            "llm_system_prompt": system_prompt,
            "llm_user_message":  user_message,
        }
        if include_raw_shap:
            result["raw_shap"] = shap_data

        return result
