# 🛡 ClaimShield ML

**Intelligent Insurance Fraud Detection Platform**

## Setup (2 steps)

### Step 1 — Add your Gemini API key
Open `config.js` and replace the placeholder:
```js
GEMINI_API_KEY: "YOUR_KEY_HERE"
```
Get a free key at: https://aistudio.google.com/app/apikey

### Step 2 — Run
```bash
node server.js
```
Then open: **http://localhost:3000**

---

## No npm install needed
Zero external dependencies. Pure Node.js built-ins only.

## Features
- XGBoost fraud scoring (simulated ensemble: XGBoost + Neural Net + Random Forest)
- SHAP explainability — top 3 plain-English reasons per claim
- Priority dashboard — claims ranked by fraud score
- Gemini AI investigation report — one click
- Gemini image + story verification — multimodal
- Behavioral analytics + fraud radar
- Transaction history analysis
- New claim submission + instant scoring
- Analytics charts

## Project Structure
```
claimshield/
├── config.js          ← PUT YOUR API KEY HERE
├── server.js          ← Node.js server (no dependencies)
├── package.json
└── public/
    ├── index.html
    ├── css/
    │   └── style.css
    └── js/
        ├── data.js    ← Claims + transaction data
        └── app.js     ← All frontend logic
```
