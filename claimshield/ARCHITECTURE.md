# ClaimShield ML: Local Custom Model Architecture

This document provides guidelines for transitioning from cloud-based AI (Gemini) and external local agents (LMStudio/Ollama) to a fully self-contained, custom-built ML ecosystem.

## 🏗 System Architecture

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

## 🛠 Project Structure (Guideline)

```text
claimshield/
├── server.js               # API Server (Cleaned: No Gemini/External APIs)
├── config.js               # Application Config (Local paths only)
├── car_classifier/         # Custom Image Classification (Image Part)
│   ├── detector.py         # PyTorch Inference Script
│   └── models/             # Trained .pth weights
├── nlp_reporting/          # Local Reporting Engine
│   ├── generator.js        # Professional Template-based generator
│   └── score_eval.py       # Custom text-to-risk analyzer
└── public/                 # Dashboard & Form UI
```

## 📋 Transformation Guidelines

### 1. Eliminating Cloud/External Dependencies
*   **Remove API Keys**: Strip `GEMINI_API_KEY` and related configuration from `config.js` and `server.js`.
*   **Abolish 'localModelIp'**: Remove the dashboard input for external IP addresses. All model calls should be internal.
*   **Replace Gemini Verification**: The `handleGeminiVerify` endpoint should ONLY rely on the custom ResNet18 model for AI-generated detection.

### 2. The Custom Image Model (Image Part)
*   **Status**: Continuous operation. The Python detector already runs locally on **Python 3.14**.
*   **Shielding**: The AI-generated check remains the first line of defense. If fraud is detected here, the entire claim is rejected instantly.

### 3. Professional Report Generation (Local)
*   **Mechanism**: The ML team will replace Gemini's prompt-based generation with a structured report generator.
*   **Implementation**: Use a local template that extracts `ensemble`, `xgb_score`, and `top3` factors to build a structured investigator report.
*   **Future**: ML team can deploy a local **Llama-3-8B** or **Mistral** model via a local Python service if text generation is a priority.

### 4. Direct Execution Model
*   **Orchestration**: All custom models should be invoked via:
    1.  **Child Process Exec**: For lightweight scripts (e.g., Image Detector).
    2.  **Local Microservice**: For persistent models (e.g., a Flask-based NLP service on Port 5000).
*   **Printing**: Every model invocation must output its findings directly to the Node.js console for debugging and transparency.

---

**Guideline Version**: 2.0 (Custom ML Focus)  
**Main Architect**: ClaimShield ML Team  
**Status**: Transition in progress 🛡️
