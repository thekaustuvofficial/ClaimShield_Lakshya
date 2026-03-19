# ClaimShield Web Team Documentation (Local Custom ML)

Version: 1.0  
Date: 2026-03-20  
Audience: Web/UI/API engineers integrating ClaimShield into the production claim workflow

---

## 1) Purpose

This guide defines how the web team should integrate ClaimShield in a **fully local**, **no-cloud**, **no external-agent** architecture.

Primary goals:
- Use local ML models only
- Keep fraud decisioning deterministic and observable
- Expose stable APIs to the React dashboard
- Support immediate blocking when image detector flags fraud

---

## 2) Target Architecture (from ML team)

```mermaid
graph TD
    subgraph "Frontend Layer"
        UI["React Dashboard"]
        Forms["Submission Form"]
    end

    subgraph "Application Layer (Node.js)"
        API["API Gateway (server.js)"]
        Orchestrator["Model Service Handler"]
        ReportEngine["Local Template Engine"]
    end

    subgraph "Custom ML Layer (Local Python)"
        ImgDet["Image Detector (ResNet18)"]
        RiskCL["Custom Fraud Classifier (XGBoost)"]
        TextCL["Local NLP Processor (Custom/DistilBERT)"]
    end

    UI --> API
    Forms --> API

    API --> Orchestrator

    Orchestrator -- "Exec (Python)" --> ImgDet
    Orchestrator -- "Local API" --> TextCL
    ReportEngine -- "JSON Data" --> TextCL

    ImgDet --> Orchestrator
    TextCL --> Orchestrator
    Orchestrator --> UI
```

---

## 3) Project Components and Responsibilities

### Frontend (React)
- Collect claim details + image(s)
- Call Node API only (never call Python services directly from browser)
- Show:
  - fraud probability
  - risk level
  - stage scores
  - top SHAP factors
  - investigator report text

### Node.js API Layer
- Authn/Authz, request validation, routing
- Model orchestration and error handling
- Local process management and logging
- Aggregation of results from image, risk, and text layers

### Python ML Layer
- Image fraud/AI-generated detector (ResNet18)
- Risk scoring engine (ClaimShield/XGBoost ensemble stack)
- Optional NLP scoring service for text risk and report enhancement

---

## 4) Hard Rules for the Transition

1. Remove all cloud and external dependencies:
   - No `GEMINI_API_KEY`
   - No Gemini endpoints
   - No LMStudio/Ollama remote IP input in dashboard

2. Keep all calls local:
   - child process for one-shot scripts
   - local HTTP microservice for persistent models

3. Image detector is first gate:
   - If image detector marks fraud, **reject claim immediately**
   - Skip downstream scoring except audit logging

4. Every model invocation must be logged in Node console:
   - input summary (non-sensitive)
   - latency
   - result summary
   - error details

---

## 5) Integration Modes (Recommended)

### Mode A (Preferred): Python FastAPI service for risk scoring
Use ClaimShield API endpoints from Node via local HTTP.

- Service entrypoint: `claimshield.api:app`
- Base URL: `http://127.0.0.1:8000`
- Endpoints:
  - `GET /health`
  - `POST /predict`
  - `POST /explain`

Pros:
- Persistent model in memory (fast)
- Clear service boundary
- Easy monitoring and retries

### Mode B: Child-process invocation for risk scoring
Node executes Python script for each request.

Pros:
- Simple to bootstrap
Cons:
- Higher latency per request
- Harder pooling, timeouts, and throughput

Use Mode B only for lightweight or low-volume flows.

---

## 6) Standard End-to-End Request Flow

1. Frontend sends claim payload to Node `POST /claims/evaluate`
2. Node validates and normalizes payload
3. Node executes image detector (child process)
4. If image fraud detected:
   - return final decision: rejected
   - include reason: image fraud gate
5. Else:
   - Node calls ClaimShield risk API `POST /predict`
   - Node calls ClaimShield explain API `POST /explain`
   - Node builds investigator report using local template engine
6. Node returns unified response to frontend

---

## 7) Request/Response Contract (Node-facing)

### 7.1 Input from frontend to Node

```json
{
  "claim_id": "CLM-2026-00123",
  "policy_number": "POL-2026-9981",
  "image_path": "/data/claims/CLM-2026-00123/front.jpg",
  "claim_data": {
    "consistency_score": 0.81,
    "incident_type": 0,
    "incident_severity": 1,
    "police_report_available": 0,
    "incident_hour_of_the_day": 2,
    "total_claim_amount": 85000,
    "claim_to_balance_ratio": 12.5,
    "spend_spike_ratio": 7.3,
    "multi_device_flag": 1,
    "multi_location_flag": 1,
    "high_login_flag": 1
  }
}
```

Note: For current legacy model bundle, some categorical fields are encoded integer IDs.

### 7.2 Image detector result (Python -> Node)

```json
{
  "ok": true,
  "image_fraud": false,
  "confidence": 0.94,
  "model": "resnet18_local",
  "latency_ms": 38
}
```

### 7.3 Risk scoring result (ClaimShield `/predict`)

```json
{
  "stage_scores": {
    "consistency_score": 0.81,
    "behavior_risk_score": 0.73,
    "claim_risk_score": 0.64
  },
  "consistency_score_source": "external_llm",
  "fraud_probability": 0.78,
  "risk_level": "HIGH",
  "risk_score_pct": 78
}
```

### 7.4 Explanation result (ClaimShield `/explain`)

```json
{
  "prediction": { "fraud_probability": 0.78, "risk_level": "HIGH" },
  "shap": {
    "behavioral": [
      {"feature":"spend_spike_ratio","feature_value":7.3,"shap_value":0.42,"direction":"increases_fraud"}
    ],
    "claim": [],
    "meta": []
  }
}
```

### 7.5 Final unified Node response to frontend

```json
{
  "claim_id": "CLM-2026-00123",
  "decision": {
    "status": "FLAGGED",
    "reason": "high_risk_score"
  },
  "image_gate": {
    "triggered": false,
    "confidence": 0.94
  },
  "risk": {
    "fraud_probability": 0.78,
    "risk_level": "HIGH",
    "risk_score_pct": 78,
    "stage_scores": {
      "consistency_score": 0.81,
      "behavior_risk_score": 0.73,
      "claim_risk_score": 0.64
    }
  },
  "top_factors": {
    "behavioral": [],
    "claim": [],
    "meta": []
  },
  "report": {
    "title": "Fraud Investigation Summary",
    "summary": "Claim exhibits strong high-risk patterns and should be held for manual review."
  },
  "timing": {
    "image_ms": 38,
    "risk_ms": 22,
    "explain_ms": 35,
    "total_ms": 121
  }
}
```

---

## 8) Local Service Setup (Web Team)

### 8.1 Python environment

- Use project virtual environment `.venv`
- Install dependencies from `requirements.txt`

### 8.2 Start ClaimShield risk API

- Set model folder env:
  - `CLAIMSHIELD_MODEL_DIR=models/`
- Start service:
  - `uvicorn claimshield.api:app --host 127.0.0.1 --port 8000`

### 8.3 Health checks

- `GET /health` should return:
  - `status: ok` and `engine_loaded: true`

If models are invalid/missing, status may be `degraded`.

---

## 9) Node Orchestrator Implementation Notes

### 9.1 Execution strategy
- Image detector: `child_process.execFile` or `spawn`
- Risk and explain: local HTTP calls to ClaimShield API
- Report generation: local template engine in Node

### 9.2 Timeouts and retries
- image detector timeout: 3s
- risk `/predict` timeout: 2s
- explain `/explain` timeout: 3s
- one retry for transient local service failures

### 9.3 Error policy
- Image detector unavailable -> fail closed for high-security mode OR fail open with manual-review flag (decide policy globally)
- Risk API unavailable -> return `PENDING_REVIEW` with technical reason

### 9.4 Logging policy
For each sub-call log:
- `claim_id`
- component (`image_detector`, `risk_predict`, `risk_explain`)
- start/end time and latency
- status (`ok`, `error`, `timeout`)
- compact output summary

Do not log raw PII or full image payloads.

---

## 10) Report Template (No LLM)

Use deterministic report sections:

1. Decision summary
2. Risk score summary (`fraud_probability`, `risk_level`)
3. Top 3 behavioral factors
4. Top 3 claim factors
5. Recommended action

Template variables:
- `ensemble` (or `fraud_probability`)
- `xgb_score` (map from stage score as needed)
- `top3` factors from SHAP arrays

---

## 11) Security and Compliance Checklist

- [ ] No cloud keys in code or env
- [ ] No external model IP fields in UI
- [ ] All model endpoints bound to localhost/private network
- [ ] Input schema validation on Node ingress
- [ ] Strict file path validation for image paths
- [ ] PII redaction in logs
- [ ] Audit trail for each claim decision

---

## 12) Known Compatibility Notes

Current provided models are a **legacy 3-file bundle**. The SDK supports this via compatibility mode.

Implications:
- Missing full preprocessing artefacts
- Many non-provided fields default to baseline values
- Categorical values may be expected as encoded integers

For best fidelity, ML team should eventually provide full artefact export:
- models
- scalers
- label encoders
- defaults
- feature lists

---

## 13) Minimal Acceptance Tests (Web Team)

1. `GET /health` returns healthy engine state
2. Valid low-risk claim returns `LOW` or `MEDIUM`
3. Suspicious claim returns higher fraud probability than low-risk claim
4. `/explain` returns non-empty SHAP arrays
5. Image fraud gate returns immediate rejection
6. Node response always includes timing and decision reason

---

## 14) Operational Runbook

### Start sequence
1. Start Python risk API
2. Start image detector service/process
3. Start Node API gateway
4. Start React frontend

### Stop sequence
1. Stop React
2. Stop Node
3. Stop Python services

### Monitoring alerts
- health endpoint degraded > 1 min
- model invocation timeout rate > 2%
- p95 total latency > 800 ms

---

## 15) Example Node Pseudocode (Orchestrator)

```js
async function evaluateClaim(req) {
  const t0 = Date.now();
  const { claim_id, image_path, claim_data } = req.body;

  // 1) Image gate
  const image = await runImageDetector(image_path);
  if (image.image_fraud) {
    return buildRejectedImageResponse(claim_id, image, Date.now() - t0);
  }

  // 2) Risk scoring
  const pred = await callLocal('http://127.0.0.1:8000/predict', { claim_data });
  const expl = await callLocal('http://127.0.0.1:8000/explain', { claim_data, top_n: 3 });

  // 3) Deterministic report
  const report = generateLocalReport({ pred, expl });

  // 4) Unified response
  return buildSuccessResponse({ claim_id, image, pred, expl, report, total_ms: Date.now() - t0 });
}
```

---

## 16) Ownership Matrix

- ML Team: model quality, retraining, artefact export
- Web Team: API contracts, orchestration, dashboard UX, logging
- DevOps: service supervision, startup ordering, observability

---

## 17) Final Recommendation

Adopt a **local microservice-first** integration for risk scoring and explanation. Keep image screening as a strict pre-gate. Use deterministic report templates now; add local LLM service later only if needed.
