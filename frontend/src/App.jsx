import { useState, useRef } from 'react';
import './index.css';

// ── Meaning strings shown below each model verdict ──────────────
const MEANINGS = {
  vggnet: {
    fall:    "VGGNet detected a person on the ground — immediate attention may be needed.",
    not_fall:"VGGNet sees a normal posture — no fall detected in this image.",
    offline: "VGGNet model is not loaded. Run research/VGGNet.py to train it.",
  },
  gradient_boosting: {
    fall:    "Body shape analysis indicates a fallen posture — unusual aspect ratio detected.",
    not_fall:"Body proportions appear upright and normal — no fallen posture found.",
    offline: "Gradient Boosting model is not loaded. Run research/GradientBoosting.py.",
  },
};

function getMeaning(modelKey, prediction) {
  const map = MEANINGS[modelKey];
  if (!map) return "";
  if (prediction === "Not Loaded") return map.offline;
  const key = prediction?.toLowerCase() === "fall" ? "fall" : "not_fall";
  return map[key] || "";
}

function getVerdictClass(prediction) {
  if (prediction === "Not Loaded") return "offline";
  return prediction?.toLowerCase() === "fall" ? "fall" : "no_fall";
}

function getVerdictLabel(prediction) {
  if (prediction === "Not Loaded") return "Model Offline";
  return prediction?.toLowerCase() === "fall" ? "⚠ FALL DETECTED" : "✓ NO FALL";
}

// ── Final Verdict Banner ─────────────────────────────────────────
function FinalVerdict({ verdict }) {
  if (!verdict) return null;

  const cls        = verdict.decision === "fall" ? "fall"
                   : verdict.decision === "not_fall" ? "not_fall"
                   : "unknown";

  const decisionLabel = verdict.decision === "fall"     ? "⚠ Fall Detected"
                      : verdict.decision === "not_fall"  ? "✓ No Fall Detected"
                      : "Unknown";

  const badgeLabel = verdict.agreement === "agree"        ? "Both models agree"
                   : verdict.agreement === "disagree"     ? "Models disagreed — safety priority"
                   : verdict.agreement === "one_model"    ? "Single model"
                   : "No models loaded";

  return (
    <div className={`final-verdict ${cls}`}>
      <span className="fv-label">System Verdict</span>
      <div className={`fv-decision ${cls}`}>
        {decisionLabel}
        <span className={`fv-badge ${verdict.agreement}`}>{badgeLabel}</span>
      </div>
      {verdict.confidence > 0 && (
        <div className="fv-conf-row">
          <span>{verdict.confidence.toFixed(1)}% confidence</span>
          <div className="fv-conf-bar">
            <div className={`fv-conf-fill ${cls}`} style={{ width: `${verdict.confidence}%` }} />
          </div>
        </div>
      )}
      <p className="fv-explanation">{verdict.explanation}</p>
    </div>
  );
}

// ── Single model result block ────────────────────────────────────
function ModelResult({ modelKey, label, resultData }) {
  if (!resultData) return null;
  const cls     = getVerdictClass(resultData.prediction);
  const verdict = getVerdictLabel(resultData.prediction);
  const meaning = getMeaning(modelKey, resultData.prediction);
  const isOffline = resultData.prediction === "Not Loaded";

  return (
    <div className="model-block">
      <span className="model-block-name">{label}</span>

      <div className="model-block-verdict">
        <span className={`verdict-badge ${cls}`}>{verdict}</span>
        {!isOffline && (
          <span className="confidence-pill">{resultData.confidence}%</span>
        )}
      </div>

      {!isOffline && (
        <div className="conf-bar-wrap">
          <div
            className={`conf-bar-fill ${cls}`}
            style={{ width: `${resultData.confidence}%` }}
          />
        </div>
      )}

      <p className="model-block-meaning">{meaning}</p>
    </div>
  );
}

// ── Main App ─────────────────────────────────────────────────────
export default function App() {
  const [file, setFile]         = useState(null);
  const [preview, setPreview]   = useState(null);
  const [isDragging, setDragging] = useState(false);
  const [isLoading, setLoading] = useState(false);
  const [results, setResults]   = useState(null);
  const [error, setError]       = useState(null);
  const fileRef = useRef(null);

  function handleFile(f) {
    if (!f.type.startsWith('image/')) {
      setError("Please upload a valid image file (JPG, PNG, etc.).");
      return;
    }
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setResults(null);
    setError(null);
  }

  function onDrag(e) {
    e.preventDefault(); e.stopPropagation();
    setDragging(e.type === "dragenter" || e.type === "dragover");
  }

  function onDrop(e) {
    e.preventDefault(); e.stopPropagation();
    setDragging(false);
    if (e.dataTransfer.files?.[0]) handleFile(e.dataTransfer.files[0]);
  }

  async function runModels() {
    if (!file) return;
    setLoading(true);
    setResults(null);
    setError(null);

    const form = new FormData();
    form.append("file", file);

    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: form,
      });
      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const data = await res.json();
      setResults(data.results);
    } catch (err) {
      setError("Cannot reach the backend. Make sure you ran: python backend/app.py");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="app-shell">

      {/* Header */}
      <header className="app-header">
        <h1>Fall Detection System</h1>
        <span className="subtitle">Comparative AI Analysis — Deep Learning vs Machine Learning</span>
      </header>

      {/* Two-column workspace */}
      <div className="workspace">

        {/* LEFT — Upload */}
        <div className="card">
          <div className="card-header">
            <h2>📷 Upload Image</h2>
          </div>
          <div className="card-body">
            <div
              className={`upload-zone ${isDragging ? "drag-active" : ""}`}
              onDragEnter={onDrag}
              onDragLeave={onDrag}
              onDragOver={onDrag}
              onDrop={onDrop}
              onClick={() => fileRef.current.click()}
            >
              {preview ? (
                <img src={preview} alt="Uploaded preview" className="preview-img" />
              ) : (
                <div className="upload-placeholder">
                  <span className="icon">🖼️</span>
                  <p>Drag &amp; drop an image here<br />or click to browse</p>
                  <p style={{ fontSize: '0.73rem', opacity: 0.7 }}>JPG, PNG, WEBP accepted</p>
                </div>
              )}
              <input
                type="file"
                accept="image/*"
                ref={fileRef}
                onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
              />
            </div>

            {error && <p className="error-msg">{error}</p>}

            <button
              className="run-btn"
              onClick={runModels}
              disabled={!file || isLoading}
            >
              {isLoading ? "Analysing…" : "Run Analysis"}
            </button>
          </div>
        </div>

        {/* RIGHT — Results */}
        <div className="card">
          <div className="card-header">
            <h2>📊 Analysis Results</h2>
          </div>
          <div className="card-body">
            {isLoading && <div className="spinner" />}

            {!isLoading && !results && (
              <div className="results-empty">
                <span className="empty-icon">🔍</span>
                <p>Upload an image and click <strong>Run Analysis</strong></p>
                <p>to see predictions from both models.</p>
              </div>
            )}

            {!isLoading && results && (
              <>
                <FinalVerdict verdict={results.final_verdict} />

                <div className="divider" />

                <ModelResult
                  modelKey="vggnet"
                  label="VGGNet — Deep Learning (Image Recognition)"
                  resultData={results.vggnet}
                />

                <div className="divider" />

                <ModelResult
                  modelKey="gradient_boosting"
                  label="Gradient Boosting — Machine Learning (Body Shape)"
                  resultData={results.gradient_boosting}
                />
              </>
            )}
          </div>
        </div>

      </div>
    </div>
  );
}
