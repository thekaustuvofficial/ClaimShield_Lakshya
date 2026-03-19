"""
ClaimShield — Multi-Stage Insurance Fraud Detection SDK
=======================================================

Quick start
-----------
# 1. Train and save models (run once, from your notebook environment)
from claimshield.trainer import train_and_export
engine = train_and_export("claimshield_final_dataset.csv", model_dir="models/")

# 2. Load and predict (in your web service)
from claimshield import ClaimShieldEngine
engine = ClaimShieldEngine.load("models/")

result  = engine.predict(claim_dict)
explain = engine.explain(claim_dict)
llm_pkg = engine.explain_for_llm(claim_dict)

# 3. Serve as REST API
#    uvicorn claimshield.api:app --port 8000
"""

from .engine import ClaimShieldEngine

__all__ = ["ClaimShieldEngine"]
__version__ = "1.0.0"
