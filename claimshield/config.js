// ======================================================
//  ClaimShield ML — Configuration
//  Mode: LOCAL CUSTOM MODELS (No cloud dependencies)
// ======================================================

module.exports = {
  PORT: 3000,

  // Local Python FastAPI ML Engine (start_ml_engine.ps1)
  ML_ENGINE_URL: "http://127.0.0.1:8000",

  // Local LM Studio — used ONLY for:
  //   1) Image AI tab: story vs. damage visual audit
  //   2) Report tab: rich natural-language investigation report
  // Set to null to disable LM Studio and use deterministic report template instead.
  LM_STUDIO_URL: "http://localhost:1234",
};
