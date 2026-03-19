"""
claimshield/api.py
──────────────────
FastAPI application exposing ClaimShield as HTTP endpoints.
Your web team calls these — no ML knowledge required.

Start the server
----------------
uvicorn claimshield.api:app --host 0.0.0.0 --port 8000

Or programmatically:
    import uvicorn
    from claimshield.api import build_app
    app = build_app(model_dir="models/")
    uvicorn.run(app, host="0.0.0.0", port=8000)
"""

from __future__ import annotations

import os
from typing import Any

# FastAPI / Pydantic are optional — web teams install them, data teams don't.
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

from .engine import ClaimShieldEngine


# ─── Request / Response schemas ───────────────────────────────────────────────

if _FASTAPI_AVAILABLE:

    class ClaimRequest(BaseModel):
        """
        Send any subset of claim fields. Unknown fields are auto-imputed.
        All values may be strings or numbers — the engine handles encoding.
        """
        claim_data: dict[str, Any] = Field(
            ...,
            example={
                "incident_type":             "Single Vehicle Collision",
                "incident_severity":         "Major Damage",
                "police_report_available":   "NO",
                "incident_hour_of_the_day":  2,
                "total_claim_amount":        85000,
                "claim_to_balance_ratio":    12.5,
                "spend_spike_ratio":         7.3,
                "multi_device_flag":         1,
            },
        )

    class BatchClaimRequest(BaseModel):
        claims: list[dict[str, Any]]

    class ExplainRequest(BaseModel):
        claim_data:       dict[str, Any]
        top_n:            int  = Field(5, ge=1, le=20)
        include_raw_shap: bool = False


# ─── App factory ──────────────────────────────────────────────────────────────

def build_app(
    model_dir: str = "models/",
    allow_origins: list[str] | None = None,
) -> "FastAPI":
    """
    Create and return a FastAPI application with ClaimShield loaded.

    Parameters
    ----------
    model_dir     : directory containing saved .pkl artefacts
    allow_origins : CORS origins (default: all, restrict in production)
    """
    if not _FASTAPI_AVAILABLE:
        raise ImportError("pip install fastapi uvicorn  to use the REST API")

    allow_origins = allow_origins or ["*"]

    engine: ClaimShieldEngine | None = None
    engine_load_error: str | None = None
    try:
        engine = ClaimShieldEngine.load(model_dir)
    except Exception as exc:
        # Keep app bootable so health checks can report setup issues.
        engine_load_error = str(exc)

    def _get_engine() -> ClaimShieldEngine:
        if engine is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "ClaimShield engine is not loaded. "
                    f"Check model_dir='{model_dir}' and artefact files."
                ),
            )
        return engine

    app = FastAPI(
        title="ClaimShield Fraud Detection API",
        description=(
            "Multi-stage insurance fraud detection. "
            "POST a claim dictionary, receive fraud probability + SHAP explanations."
        ),
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Health check ──────────────────────────────────────────────────────────
    @app.get("/health", tags=["system"])
    def health() -> dict:
        """Returns service status and model loading state."""
        if engine is None:
            return {
                "status": "degraded",
                "engine_loaded": False,
                "engine": "ClaimShieldEngine v1.0",
                "model_dir": model_dir,
                "error": engine_load_error,
            }
        return {
            "status": "ok",
            "engine_loaded": True,
            "engine": "ClaimShieldEngine v1.0",
            "model_dir": model_dir,
        }

    # ── Single prediction ─────────────────────────────────────────────────────
    @app.post("/predict", tags=["inference"])
    def predict(req: ClaimRequest) -> dict:
        """
        Run the 4-stage pipeline on one claim.

        Returns fraud_probability, risk_level, and per-stage scores.
        """
        try:
            return _get_engine().predict(req.claim_data)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=500, detail="Prediction failed")

    # ── Batch prediction ──────────────────────────────────────────────────────
    @app.post("/predict/batch", tags=["inference"])
    def predict_batch(req: BatchClaimRequest) -> list[dict]:
        """Run prediction on a list of claims in one call."""
        try:
            return _get_engine().predict_batch(req.claims)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=500, detail="Batch prediction failed")

    # ── SHAP explanation (raw data) ───────────────────────────────────────────
    @app.post("/explain", tags=["explainability"])
    def explain(req: ExplainRequest) -> dict:
        """
        Return raw SHAP values for all three ML stages.

        The response includes:
        - behavioral: top features from the behavioral risk model
        - claim:      top features from the claim risk model
        - meta:       top features from the final meta-model
        """
        try:
            runtime_engine = _get_engine()
            shap_data  = runtime_engine.explain(req.claim_data)
            prediction = runtime_engine.predict(req.claim_data)
            # Trim to top_n
            for k in ("behavioral", "claim", "meta"):
                shap_data[k] = shap_data[k][: req.top_n]
            return {"prediction": prediction, "shap": shap_data}
        except HTTPException:
            raise
        except ImportError as exc:
            raise HTTPException(
                status_code=501,
                detail=f"SHAP not installed on server: {exc}",
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=500, detail="Explanation failed")

    # ── LLM-ready explanation ─────────────────────────────────────────────────
    @app.post("/explain/llm", tags=["explainability"])
    def explain_for_llm(req: ExplainRequest) -> dict:
        """
        Returns a structured payload ready to send straight to an LLM.

        Includes:
        - prediction          : fraud score + risk level
        - top_drivers         : top SHAP features per model
        - llm_system_prompt   : copy-paste into your LLM system prompt
        - llm_user_message    : copy-paste as the LLM user message
        """
        try:
            return _get_engine().explain_for_llm(
                req.claim_data,
                top_n=req.top_n,
                include_raw_shap=req.include_raw_shap,
            )
        except HTTPException:
            raise
        except ImportError as exc:
            raise HTTPException(status_code=501, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except Exception:
            raise HTTPException(status_code=500, detail="LLM explanation payload generation failed")

    return app


# ── Default app instance (used by uvicorn claimshield.api:app) ────────────────
_MODEL_DIR = os.environ.get("CLAIMSHIELD_MODEL_DIR", "models/")
app = build_app(model_dir=_MODEL_DIR)
