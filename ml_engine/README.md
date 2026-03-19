# 🛡️ ClaimShield SDK

Production framework wrapping the ClaimShield multi-stage fraud detection system.  
Data scientists train models in a notebook; web teams integrate via clean Python functions or REST API — no ML knowledge required.

---

## 📦 Package layout

```
claimshield_sdk/
├── claimshield/
│   ├── __init__.py       ← public API: ClaimShieldEngine
│   ├── engine.py         ← core predict / explain / explain_for_llm
│   ├── trainer.py        ← train from CSV → save models
│   ├── exporter.py       ← export from running notebook
│   └── api.py            ← FastAPI REST server
├── examples/
│   └── usage_examples.py ← runnable examples for every use case
├── tests/
│   └── test_engine.py    ← pytest test suite
└── requirements.txt
```

---

## ⚡ Quick start

### Step 1 — Install

```bash
pip install -r requirements.txt
```

### Step 2 — Train and save models (data science team, run once)

**Option A — from CSV directly:**
```python
from claimshield.trainer import train_and_export

engine = train_and_export(
    csv_path  = "claimshield_final_dataset.csv",
    model_dir = "models/",
)
```

**Option B — export from existing notebook** (paste at bottom of notebook):
```python
from claimshield.exporter import export_from_notebook

engine = export_from_notebook(
    beh_model          = beh_model,
    clm_model          = clm_model,
    meta_model         = meta_model,
    scaler_beh         = scaler_beh,
    scaler_clm         = scaler_clm,
    scaler_meta        = scaler_meta,
    label_encoders     = _label_encoders,
    col_defaults       = _col_defaults,
    all_behavioral     = ALL_BEHAVIORAL,
    all_claim          = ALL_CLAIM,
    meta_feature_names = META_FEATURE_NAMES,
    meta_raw_cols      = META_RAW,
    model_dir          = "models/",
)
```

This creates a `models/` folder. Hand this folder to your web team — they never touch the training code.

---

## 🔌 Web team integration

### Load the engine

```python
from claimshield import ClaimShieldEngine

engine = ClaimShieldEngine.load("models/")  # load once at app startup
```

---

### `engine.predict(claim_dict)` — fraud score

```python
result = engine.predict({
    "incident_type":            "Single Vehicle Collision",
    "incident_severity":        "Major Damage",
    "police_report_available":  "NO",
    "incident_hour_of_the_day": 2,
    "total_claim_amount":       85000,
    "claim_to_balance_ratio":   12.5,
    "spend_spike_ratio":        7.3,
    "multi_device_flag":        1,
})

# Returns:
# {
#   "stage_scores": {
#       "consistency_score":   0.32,    # 0=suspicious, 1=consistent
#       "behavior_risk_score": 0.9995,  # 0=normal, 1=very risky
#       "claim_risk_score":    0.0156,  # 0=low risk, 1=high risk
#   },
#   "consistency_score_source": "heuristic",  # or "external_llm"
#   "fraud_probability": 0.395,         # 0.0 – 1.0
#   "risk_level":        "MEDIUM",      # "LOW" | "MEDIUM" | "HIGH"
#   "risk_score_pct":    39,            # integer 0-100 (for progress bars)
# }
```

Only send fields you have — missing fields are auto-imputed from training data.

---

### `engine.predict_batch(records)` — bulk scoring

```python
import pandas as pd

df      = pd.read_csv("new_claims.csv")
records = df.to_dict(orient="records")
results = engine.predict_batch(records)

df["fraud_probability"] = [r["fraud_probability"] for r in results]
df["risk_level"]        = [r["risk_level"]        for r in results]
```

---

### `engine.explain(claim_dict)` — raw SHAP data

Returns per-feature SHAP values for all three ML stages, sorted by impact.  
Use this to build waterfall charts, feature importance bars, etc.

```python
shap_data = engine.explain(claim)

# Returns:
# {
#   "behavioral": [
#       {
#           "feature":       "spend_spike_ratio",
#           "shap_value":     0.421,        # positive = pushes toward fraud
#           "feature_value":  7.3,          # actual value in this claim
#           "direction":      "increases_fraud"
#       },
#       ...  # sorted descending by |shap_value|
#   ],
#   "claim":  [ ... ],
#   "meta":   [ ... ],
#   "base_values": {
#       "behavioral": 0.22,   # model's average prediction (base rate)
#       "claim":      0.19,
#       "meta":       0.24,
#   }
# }
```

---

### `engine.explain_for_llm(claim_dict)` — LLM-ready payload

Returns a complete package for generating human-readable fraud analyst narratives.

```python
payload = engine.explain_for_llm(claim, top_n=5)

# ── Send to OpenAI ──────────────────────────────────────────────────────────
import openai
response = openai.chat.completions.create(
    model    = "gpt-4o",
    messages = [
        {"role": "system", "content": payload["llm_system_prompt"]},
        {"role": "user",   "content": payload["llm_user_message"]},
    ],
)
narrative = response.choices[0].message.content

# ── Send to Anthropic Claude ────────────────────────────────────────────────
import anthropic
client = anthropic.Anthropic()
response = client.messages.create(
    model    = "claude-sonnet-4-6",
    max_tokens = 1024,
    system   = payload["llm_system_prompt"],
    messages = [{"role": "user", "content": payload["llm_user_message"]}],
)
narrative = response.content[0].text
```

`payload` structure:
```python
{
    "prediction": {
        "fraud_probability": 0.395,
        "risk_level":        "MEDIUM",
        "stage_scores":      { ... },
    },
    "top_drivers": {
        "behavioral": [ { "feature", "shap_value", "feature_value", "direction" }, ... ],
        "claim":      [ ... ],
        "meta":       [ ... ],
    },
    "llm_system_prompt": "You are a senior insurance fraud analyst...",
    "llm_user_message":  "Here is the ClaimShield analysis for claim POL-...\n```json\n{...}\n```",
}
```

---

## 🌐 REST API (optional)

Start the server:
```bash
# Set model directory
export CLAIMSHIELD_MODEL_DIR=models/

uvicorn claimshield.api:app --host 0.0.0.0 --port 8000
```

Interactive docs available at `http://localhost:8000/docs`

| Method | Endpoint         | Description                              |
|--------|-----------------|------------------------------------------|
| GET    | `/health`        | Health check                             |
| POST   | `/predict`       | Single claim fraud score                 |
| POST   | `/predict/batch` | Batch claim scoring                      |
| POST   | `/explain`       | Raw SHAP data for all stages             |
| POST   | `/explain/llm`   | LLM-ready payload (system + user prompt) |

**Example curl:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "claim_data": {
      "incident_type": "Single Vehicle Collision",
      "incident_hour_of_the_day": 2,
      "total_claim_amount": 85000,
      "spend_spike_ratio": 7.3,
      "multi_device_flag": 1
    }
  }'
```

**Response:**
```json
{
  "stage_scores": {
    "consistency_score":   0.32,
    "behavior_risk_score": 0.9995,
    "claim_risk_score":    0.0156
  },
  "fraud_probability": 0.395,
  "risk_level":        "MEDIUM",
  "risk_score_pct":    39
}
```

---

## 🖥️ Simple web app (no LLM)

Use the included Streamlit demo to manually enter key fields,
provide the image/text consistency score directly, and view prediction + SHAP.

```bash
streamlit run web_app.py
```

What it shows:
- Fraud probability, risk level, and risk score %
- Stage scores (including `consistency_score_source`)
- SHAP tables for behavioral, claim, and meta stages

---

## 🧪 Tests

```bash
pytest tests/ -v
```

---

## 🔄 Risk level thresholds

| Range              | Level  | Recommended action                     |
|--------------------|--------|----------------------------------------|
| `< 0.35`  (< 35%)  | LOW    | Auto-approve, log for audit            |
| `0.35–0.65`        | MEDIUM | Queue for human review                 |
| `>= 0.65` (≥ 65%)  | HIGH   | Flag, halt payment, priority review    |

Thresholds are defined in `engine.py → RISK_THRESHOLDS` and can be changed without retraining.

---

## 🗂️ models/ directory contents

After export, `models/` contains these files (one per artefact):

```
models/
├── beh_model.pkl           # Stage 2: behavioral GBM
├── clm_model.pkl           # Stage 3: claim GBM
├── meta_model.pkl          # Stage 4: logistic regression
├── scaler_beh.pkl          # StandardScaler for behavioral features
├── scaler_clm.pkl          # StandardScaler for claim features
├── scaler_meta.pkl         # StandardScaler for meta features
├── label_encoders.pkl      # dict of LabelEncoders (one per categorical)
├── col_defaults.pkl        # imputation defaults (medians / modes)
├── all_behavioral.pkl      # ordered list of behavioral feature names
├── all_claim.pkl           # ordered list of claim feature names
├── meta_feature_names.pkl  # ordered list of meta feature names
└── meta_raw_cols.pkl       # raw columns passed to meta-model
```
