// ============================================================
//  ClaimShield ML — Node.js Orchestration Gateway
//  Pipeline:
//    1) Image Fraud Guard (car_classifier_detector.py)
//    2) ML Risk Scoring   (FastAPI http://127.0.0.1:8000/predict)
//    3) SHAP Explanation  (FastAPI http://127.0.0.1:8000/explain)
//    4) Deterministic Report OR LM Studio (Report tab)
//    5) LM Studio image audit (Image AI tab only)
// ============================================================

const http = require("http");
const fs = require("fs");
const path = require("path");
const { exec } = require("child_process");
const os = require("os");
const config = require("./config");

const PORT = config.PORT || 3000;
const ML_ENGINE = config.ML_ENGINE_URL || "http://127.0.0.1:8000";
const LM_STUDIO = config.LM_STUDIO_URL || "http://192.168.137.1:1234";
const PUBLIC = path.join(__dirname, "public");

const PYTHON_EXE = "C:\\Users\\KAUSTUV\\AppData\\Local\\Python\\pythoncore-3.14-64\\python.exe";
const IMG_SCRIPT = path.join(__dirname, "..", "AI MODEL", "car_classifier_detector.py");
const IMG_MODEL = path.join(__dirname, "..", "AI MODEL", "models", "car_classifier_best.pth");

const MIME = {
  ".html": "text/html", ".css": "text/css", ".js": "application/javascript",
  ".json": "application/json", ".png": "image/png", ".jpg": "image/jpeg",
  ".svg": "image/svg+xml", ".ico": "image/x-icon"
};

// ── Helpers ───────────────────────────────────────────────────────────────────

function readBody(req) {
  return new Promise((resolve, reject) => {
    let data = "";
    req.on("data", c => data += c);
    req.on("end", () => { try { resolve(JSON.parse(data)); } catch { resolve({}); } });
    req.on("error", reject);
  });
}

function json(res, code, data) {
  res.writeHead(code, { "Content-Type": "application/json", "Access-Control-Allow-Origin": "*" });
  res.end(JSON.stringify(data));
}

function serveStatic(req, res) {
  const filePath = path.join(PUBLIC, req.url === "/" ? "/index.html" : req.url);
  const ext = path.extname(filePath);
  fs.readFile(filePath, (err, data) => {
    if (err) {
      fs.readFile(path.join(PUBLIC, "index.html"), (e2, d2) => {
        if (e2) { res.writeHead(404); res.end("Not found"); }
        else { res.writeHead(200, { "Content-Type": "text/html" }); res.end(d2); }
      });
    } else {
      res.writeHead(200, { "Content-Type": MIME[ext] || "text/plain" });
      res.end(data);
    }
  });
}

/**
 * Legacy 3-file model bundle loaded in compatibility mode — no label encoders
 * are persisted. These mappings mirror sklearn LabelEncoder(alphabetical order)
 * as used during training. Without this, all categoricals pass as raw strings
 * and every prediction collapses to ~0.
 */
const LEGACY_CAT_ENCODE = {
  incident_type: {
    "Multi-vehicle Collision": 1, "Parked Car": 2,
    "Single Vehicle Collision": 3, "Vehicle Theft": 4,
  },
  incident_severity: {
    "Major Damage": 0, "Minor Damage": 1,
    "Total Loss": 2, "Trivial Damage": 3,
  },
  police_report_available: { "NO": 0, "YES": 1 },
  collision_type: {
    "Front Collision": 0, "Rear Collision": 1,
    "Side Collision": 2, "?": 3,
  },
  property_damage: { "NO": 0, "YES": 1, "?": 2 },
  insured_sex: { "FEMALE": 0, "MALE": 1 },
  insured_education_level: {
    "Associate": 0, "College": 1, "High School": 2,
    "JD": 3, "MD": 4, "Masters": 5, "PhD": 6,
  },
  insured_relationship: {
    "husband": 0, "not-in-family": 1, "other-relative": 2,
    "own-child": 3, "unmarried": 4, "wife": 5,
  },
  insured_occupation: {
    "adm-clerical": 0, "armed-forces": 1, "craft-repair": 2,
    "exec-managerial": 3, "farming-fishing": 4, "handlers-cleaners": 5,
    "machine-op-inspct": 6, "other-service": 7, "priv-house-serv": 8,
    "prof-specialty": 9, "protective-serv": 10, "sales": 11,
    "tech-support": 12, "transport-moving": 13,
  },
  authorities_contacted: {
    "Ambulance": 0, "Fire": 1, "None": 2, "Other": 3, "Police": 4,
  },
};

/** Encode a raw claim_data dict, converting strings → ints for legacy model. */
function encodeCategoricals(raw) {
  const out = { ...raw };
  for (const [field, mapping] of Object.entries(LEGACY_CAT_ENCODE)) {
    if (field in out && typeof out[field] === "string") {
      const encoded = mapping[out[field]];
      out[field] = encoded !== undefined ? encoded : 0;
    }
  }
  // Ensure key numeric fields are numbers
  const numFields = [
    "total_claim_amount", "incident_hour_of_the_day", "bodily_injuries",
    "months_as_customer", "claim_to_balance_ratio", "spend_spike_ratio",
    "multi_device_flag", "multi_location_flag", "high_login_flag",
    "number_of_vehicles_involved", "witnesses", "injury_claim",
    "vehicle_claim", "property_claim",
  ];
  for (const f of numFields) {
    if (f in out) out[f] = Number(out[f]) || 0;
  }
  return out;
}

/**
 * Async HTTP request to LM Studio /v1/chat/completions.
 * Supports Multimodal (if imageBase64 provided) or Text-only.
 */
async function callLMStudio(prompt, imageBase64 = null, overrideUrl = null, overrideModel = null) {
  const targetUrl = overrideUrl || config.LM_STUDIO_URL;
  if (!targetUrl) throw new Error("LM Studio URL not configured in config.js");
  const baseUrl = targetUrl.replace(/\/v1.*$/, "").replace(/\/$/, "");
  const modelId = overrideModel || "ministral-3-3b-instruct-2512";

  console.log(`  [lm-studio] → ${baseUrl} | model=${modelId} | multimodal=${!!imageBase64}`);
  
  const content = imageBase64 ? [
    { type: "text", text: prompt },
    { type: "image_url", image_url: { url: `data:image/jpeg;base64,${imageBase64}` } }
  ] : prompt;

  const controller = new AbortController();
  const timeout    = setTimeout(() => controller.abort(), 60000); // 60s timeout

  try {
    const response = await fetch(`${baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal:  controller.signal,
      body: JSON.stringify({
        model: modelId,
        messages: [{ role: "user", content }],
        temperature: 0.1,
        max_tokens: 700,
        stream: false
      })
    });

    if (!response.ok) {
      const err = await response.text();
      throw new Error(`LM Studio HTTP ${response.status}: ${err.slice(0, 100)}`);
    }
    const data = await response.json();
    return data.choices?.[0]?.message?.content || "";
  } finally {
    clearTimeout(timeout);
  }
}

/** Async HTTP POST to a local service (no HTTPS needed for localhost). */
async function localPost(url, payload, timeoutMs = 5000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

/** Classify an image via the local Python car classifier. Returns { isFake, isReal, output }. */
function runImageGuard(imageBase64) {
  return new Promise((resolve) => {
    const tempPath = path.join(os.tmpdir(), `img_${Date.now()}.jpg`);
    fs.writeFile(tempPath, Buffer.from(imageBase64, "base64"), (err) => {
      if (err) return resolve({ error: "Failed to save temp image" });

      const t0 = Date.now();
      exec(`"${PYTHON_EXE}" "${IMG_SCRIPT}" "${tempPath}" "${IMG_MODEL}"`, (error, stdout) => {
        fs.unlink(tempPath, () => { });
        const output = stdout ? stdout.trim() : "";
        const latency = Date.now() - t0;
        console.log(`  [image_detector] latency=${latency}ms | ${output.split("\n").pop()}`);
        resolve({
          isFake: output.includes("[FAKE/AI CAR]"),
          isReal: output.includes("[REAL CAR]"),
          latency,
          output,
        });
      });
    });
  });
}

/** Build a deterministic investigator report from ML engine output. No LLM needed. */
function buildDeterministicReport(pred, expl, claimData) {
  const prob = Math.round((pred.fraud_probability || 0) * 100);
  const risk = pred.risk_level || "UNKNOWN";
  const stages = pred.stage_scores || {};

  const topBeh = (expl?.shap?.behavioral || []).slice(0, 3);
  const topClm = (expl?.shap?.claim || []).slice(0, 3);

  const action = risk === "HIGH" || risk === "CRITICAL"
    ? "Hold for manual investigator review before processing."
    : risk === "MEDIUM"
      ? "Flag for secondary review. Do not auto-approve."
      : "Low risk. Standard processing applies.";

  const shapLine = (f) =>
    `• ${f.feature.replace(/_/g, " ")} (${f.direction === "increases_fraud" ? "↑" : "↓"} ${Math.abs(f.shap_value).toFixed(3)})`;

  return [
    `FRAUD INVESTIGATION SUMMARY`,
    `═══════════════════════════`,
    `Decision: ${risk} RISK — ${prob}% fraud probability`,
    ``,
    `Stage Scores:`,
    `  Consistency : ${Math.round((stages.consistency_score || 0) * 100)}%`,
    `  Behavioral  : ${Math.round((stages.behavior_risk_score || 0) * 100)}%`,
    `  Claim       : ${Math.round((stages.claim_risk_score || 0) * 100)}%`,
    ``,
    topBeh.length ? `Top Behavioral Signals:\n${topBeh.map(shapLine).join("\n")}` : "",
    topClm.length ? `\nTop Claim Signals:\n${topClm.map(shapLine).join("\n")}` : "",
    ``,
    `Recommended Action: ${action}`,
    ``,
    `Generated by ClaimShield ML Engine v1.0 — ${new Date().toISOString()}`,
  ].filter(l => l !== null).join("\n");
}

// ── Route Handlers ────────────────────────────────────────────────────────────

/** GET /api/ml/health — proxy health check of the FastAPI ML engine. */
async function handleMLHealth(req, res) {
  try {
    const ctrl = new AbortController();
    setTimeout(() => ctrl.abort(), 3000);
    const resp = await fetch(`${ML_ENGINE}/health`, { signal: ctrl.signal });
    const data = await resp.json();
    json(res, 200, data);
  } catch (err) {
    json(res, 503, { status: "unavailable", engine_loaded: false, error: err.message });
  }
}

/**
 * POST /api/claims/evaluate — PRIMARY CLAIM EVALUATION ENDPOINT
 */
async function handleEvaluateClaim(req, res) {
  const body = await readBody(req);
  const { claim_data = {}, imageBase64, story, claim_id = `CLM-${Date.now()}` } = body;
  const t0 = Date.now();
  let image_ms = 0;

  console.log(`\n[evaluate] ${claim_id} — starting pipeline`);

  const encoded_claim_data = encodeCategoricals(claim_data);

  if (imageBase64) {
    console.log(`  [evaluate] running image guard...`);
    const guard = await runImageGuard(imageBase64);
    image_ms = guard.latency || 0;

    if (guard.error) {
      console.warn(`  [evaluate] image guard error: ${guard.error}`);
    } else if (guard.isFake) {
      console.log(`  🚨 [evaluate] IMAGE FRAUD DETECTED — rejecting immediately`);
      return json(res, 200, {
        claim_id,
        decision: { status: "REJECTED", reason: "image_fraud_gate" },
        image_gate: { triggered: true, image_fraud: true, confidence: 1.0 },
        risk: { fraud_probability: 1.0, risk_level: "CRITICAL", risk_score_pct: 100, stage_scores: {} },
        top_factors: { behavioral: [], claim: [], meta: [] },
        report: {
          title: "AUTOMATIC REJECTION — AI-Generated Image Detected",
          summary: "The submitted image was flagged by the local AI fraud detector as synthetic or AI-generated."
        },
        timing: { image_ms, risk_ms: 0, explain_ms: 0, total_ms: Date.now() - t0 }
      });
    }
  }

  let pred = null;
  let risk_ms = 0;
  try {
    const t1 = Date.now();
    pred = await localPost(`${ML_ENGINE}/predict`, { claim_data: encoded_claim_data });
    risk_ms = Date.now() - t1;
  } catch (err) {
    return json(res, 503, { error: `ML Engine unreachable` });
  }

  let expl = null;
  let explain_ms = 0;
  try {
    const t2 = Date.now();
    expl = await localPost(`${ML_ENGINE}/explain`, { claim_data: encoded_claim_data, top_n: 3 }, 5000);
    explain_ms = Date.now() - t2;
  } catch (err) { }

  // ── Dynamic LM config from client (or fallback to server config) ─────────
  const dynamicLMUrl   = body.lm_studio_url || config.LM_STUDIO_URL;
  const dynamicLMModel = body.lm_model_id   || "ministral-3-3b-instruct-2512";

  // ── Format SHAP facts for both LLM calls ─────────────────────────────────
  const shapFacts = [
    ...(expl?.shap?.behavioral || []).map(f => `  • ${f.feature.replace(/_/g," ")} (${f.direction === "increases_fraud" ? "↑" : "↓"} ${Math.abs(f.shap_value).toFixed(3)})`),
    ...(expl?.shap?.claim      || []).map(f => `  • ${f.feature.replace(/_/g," ")} (${f.direction === "increases_fraud" ? "↑" : "↓"} ${Math.abs(f.shap_value).toFixed(3)})`)
  ].slice(0, 8).join("\n") || "  • No SHAP data available";

  // ════════════════════════════════════════════════
  // LLM CALL 1 — Image + Story Verification (JSON)
  // ════════════════════════════════════════════════
  const verifyPrompt = `You are a senior insurance fraud investigator.
Verify this claim using the photo${imageBase64 ? "" : " (no photo provided)"}, story, and ML risk data.

CLAIM: ${claim_data.incident_type || "Unknown"} — ${claim_data.incident_severity || "Unknown"}
RISK: ${pred.risk_level} (${pred.risk_score_pct}% fraud probability by ML)
STORY: "${story || "No story provided"}"

ML RISK FACTORS (SHAP):
${shapFacts}

Respond ONLY with valid JSON, no markdown or extra text:
{"match_score":<0-100>,"verdict":"<one sentence professional verdict>","flags":[{"type":"<flag name>","detail":"<explanation>","severity":"HIGH|MEDIUM|LOW"}]}`;

  let llmVerify = { match_score: 50, verdict: "LLM unavailable — using ML score only.", flags: [] };
  try {
    console.log(`  📡 [LLM CALL 1/2] Image+Story Verification → ${dynamicLMUrl}`);
    const raw1    = await callLMStudio(verifyPrompt, imageBase64 || null, dynamicLMUrl, dynamicLMModel);
    const clean1  = raw1.replace(/```json|```/g, "").trim();
    llmVerify     = JSON.parse(clean1);
    console.log(`  ✅ [LLM CALL 1/2] Verification complete — match_score=${llmVerify.match_score}`);
  } catch (e) {
    console.error(`  ❌ [LLM CALL 1/2] FAILED: ${e.message}`);
    llmVerify.verdict = `Verification failed: ${e.message}`;
  }

  // ════════════════════════════════════════════════
  // LLM CALL 2 — SHAP Investigation Report (text)
  // ════════════════════════════════════════════════
  const reportPrompt = `You are a senior insurance fraud investigator writing an official case report.

CLAIM ID: ${claim_id}
AMOUNT: Rs. ${claim_data.total_claim_amount || 0}
INCIDENT: ${claim_data.incident_type || "Unknown"} (${claim_data.incident_severity || "Unknown"})
ML FRAUD RISK: ${pred.risk_level} — ${pred.risk_score_pct}% probability
ML STAGE SCORES:
  - Consistency  : ${Math.round((pred.stage_scores?.consistency_score  || 0) * 100)}%
  - Behavioral   : ${Math.round((pred.stage_scores?.behavior_risk_score|| 0) * 100)}%
  - Claim Risk   : ${Math.round((pred.stage_scores?.claim_risk_score   || 0) * 100)}%

TOP ML RISK FACTORS (SHAP):
${shapFacts}

IMAGE+STORY AUDIT RESULT:
  Match Score: ${llmVerify.match_score}%
  Verdict: ${llmVerify.verdict}

Write a professional 3-section investigation report:
1. CASE SUMMARY (2-3 sentences)
2. KEY FRAUD INDICATORS (bullet points referencing the SHAP factors above)
3. RECOMMENDED ACTION`;

  let llmReport = "Report generation failed — LLM unavailable.";
  try {
    console.log(`  📡 [LLM CALL 2/2] SHAP Investigation Report → ${dynamicLMUrl}`);
    llmReport = await callLMStudio(reportPrompt, null, dynamicLMUrl, dynamicLMModel);
    console.log(`  ✅ [LLM CALL 2/2] Report generated (${llmReport.length} chars)`);
  } catch (e) {
    console.error(`  ❌ [LLM CALL 2/2] FAILED: ${e.message}`);
    llmReport = `Report generation failed: ${e.message}`;
  }

  const riskPct  = pred.risk_score_pct || 0;
  const decision = riskPct >= 65 ? "FLAGGED" : riskPct >= 35 ? "REVIEW" : "APPROVED";

  return json(res, 200, {
    claim_id,
    decision: { status: decision, reason: "ml_risk_score" },
    image_gate: { triggered: !!imageBase64, image_fraud: false, match_score: llmVerify.match_score },
    risk: {
      fraud_probability: pred.fraud_probability,
      risk_level: pred.risk_level,
      risk_score_pct: pred.risk_score_pct,
      stage_scores: pred.stage_scores || {},
    },
    top_factors: {
      behavioral: expl?.shap?.behavioral || [],
      claim: expl?.shap?.claim || [],
    },
    llm_verify: llmVerify,
    report: {
      title: "Fraud Investigation Summary",
      summary: llmVerify.verdict,
      full_report: llmReport,
    },
    timing: { image_ms, risk_ms, explain_ms, total_ms: Date.now() - t0 },
  });
}

/**
 * POST /api/gemini/verify-image — Image AI Tab
 */
async function handleVerifyImage(req, res) {
  const body = await readBody(req);
  const { imageBase64, story, claim } = body;
  if (!story) return json(res, 400, { error: "No story provided." });

  const dynamicLMUrl   = body.lm_studio_url || config.LM_STUDIO_URL;
  const dynamicLMModel = body.lm_model_id   || "ministral-3-3b-instruct-2512";
  if (!dynamicLMUrl) return json(res, 503, { error: "LM Studio not configured." });

  if (imageBase64) {
    const guard = await runImageGuard(imageBase64);
    if (guard.isFake) {
      return json(res, 200, {
        match_score: 0,
        verdict: "AI-Generated Image Detected — Fraud Confirmed",
        flags: [{ type: "AI-Generation Scan", detail: "Local detector flagged this image as AI-generated.", severity: "CRITICAL" }]
      });
    }
  }

  const shapText = (claim?.top3 || []).map(f => `• ${f.label} (SHAP ${f.shap})`).join('\n') || "No flags detected.";

  const textPrompt = `You are an insurance fraud analyst. 
Analyze the story and photo. 
Claimant's story: "${story}"
${claim ? `Claim amount: Rs.${claim.total_claim_amount || 0} | Incident: ${claim.incident_type || "N/A"}` : ""}
${imageBase64 ? "Analyze the attached image against the story." : "Analyze the story for inconsistencies."}

ML RISK FACTORS (SHAP):
${shapText}

Return ONLY valid JSON, no markdown:
{"match_score":<0-100>,"verdict":"<one sentence>","flags":[{"type":"<name>","detail":"<explanation>","severity":"HIGH|MEDIUM|LOW"}]}`;

  console.log(`  📡 [verify-image] calling LM Studio (host=${dynamicLMUrl})`);

  try {
    const raw = await callLMStudio(textPrompt, imageBase64, dynamicLMUrl, dynamicLMModel);
    const cleaned = raw.replace(/```json|```/g, "").trim();
    return json(res, 200, JSON.parse(cleaned));
  } catch (e) {
    return json(res, 502, { error: `LM Studio failed: ${e.message}` });
  }
}

/**
 * POST /api/gemini/report — Report Tab
 */
async function handleReport(req, res) {
  const body = await readBody(req);
  const { claim } = body;
  if (!claim) return json(res, 400, { error: "No claim data" });

  const dynamicLMUrl   = body.lm_studio_url || config.LM_STUDIO_URL;
  const dynamicLMModel = body.lm_model_id   || "ministral-3-3b-instruct-2512";
  if (!dynamicLMUrl) return json(res, 503, { error: "LM Studio not configured." });

  const shapText = (claim.top3 || []).map(f => `• ${f.label} (SHAP ${f.shap})`).join('\n') || "No flags detected.";

  console.log(`  📡 [report] generating case investigation summary (host=${dynamicLMUrl})`);

  const prompt = `You are a senior insurance fraud investigator. Write a professional investigation report for:
Claim ID: ${claim.claim_id} | Amount: Rs.${claim.total_claim_amount}
Fraud Risk: ${claim.risk} — Score: ${claim.ensemble}%

Ensemble Risk Factors (SHAP):
${shapText}

Write a Case Summary, Key Fraud Indicators (mentioning the SHAP results), and Recommended Action.`;

  try {
    const text = await callLMStudio(prompt, null, dynamicLMUrl, dynamicLMModel);
    return json(res, 200, { report: text });
  } catch (e) {
    return json(res, 502, { error: `Report generation failed: ${e.message}` });
  }
}

const server = http.createServer(async (req, res) => {
  const url = req.url.split("?")[0];
  if (req.method === "OPTIONS") {
    res.writeHead(204, { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "Content-Type" });
    return res.end();
  }
  if (req.method === "GET" && url === "/api/ml/health") return handleMLHealth(req, res);
  if (req.method === "POST" && url === "/api/claims/evaluate") return handleEvaluateClaim(req, res);
  if (req.method === "POST" && url === "/api/gemini/verify-image") return handleVerifyImage(req, res);
  if (req.method === "POST" && url === "/api/gemini/report") return handleReport(req, res);
  serveStatic(req, res);
});

server.listen(PORT, () => {
  console.log(`🛡  ClaimShield ML ON http://localhost:${PORT}`);
});
