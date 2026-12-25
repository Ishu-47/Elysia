import { useEffect, useRef, useState } from 'react';
import './App.css';

const API = 'http://127.0.0.1:8000';

function RiskGauge({ score = 0, level = 'low' }) {
  const r = 46;
  const circ = 2 * Math.PI * r;
  const pct = Math.max(0, Math.min(100, score));
  const offset = circ - (pct / 100) * circ;
  const color = level === 'high' ? '#f43f5e' : level === 'medium' ? '#f59e0b' : '#10b981';

  return (
    <div className="gauge-wrap">
      <svg width="116" height="116" className="gauge-svg">
        <circle cx="58" cy="58" r={r} className="gauge-track" />
        <circle
          cx="58"
          cy="58"
          r={r}
          className="gauge-fill"
          stroke={color}
          strokeDasharray={circ}
          strokeDashoffset={offset}
        />
      </svg>
      <div className="gauge-score" style={{ color }}>{score.toFixed(1)}</div>
      <span className={`pill ${level}`}>{level} risk</span>
    </div>
  );
}

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem('elysia_token') || '');
  const [authMode, setAuthMode] = useState('login');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [authErr, setAuthErr] = useState('');
  const [authBusy, setAuthBusy] = useState(false);

  const [calls, setCalls] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [detail, setDetail] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [highlightedSeg, setHighlightedSeg] = useState(null);

  const fileInputRef = useRef(null);
  const segRefs = useRef({});

  const headers = token ? { Authorization: `Bearer ${token}` } : {};

  async function handleAuth(e) {
    e.preventDefault();
    setAuthErr('');
    setAuthBusy(true);
    try {
      const res = await fetch(`${API}/auth/${authMode}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email, password }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Authentication failed');
      localStorage.setItem('elysia_token', data.access_token);
      setToken(data.access_token);
    } catch (err) {
      setAuthErr(err.message);
    } finally {
      setAuthBusy(false);
    }
  }

  function logout() {
    localStorage.removeItem('elysia_token');
    setToken('');
    setCalls([]);
    setSelectedId(null);
    setDetail(null);
  }

  async function fetchCalls() {
    if (!token) return;
    const res = await fetch(`${API}/calls`, { headers });
    if (res.status === 401) return logout();
    const data = await res.json();
    setCalls(data);
    if (!selectedId && data.length > 0) setSelectedId(data[0].id);
  }

  async function fetchDetail(id) {
    if (!token || !id) return;
    const res = await fetch(`${API}/calls/${id}`, { headers });
    if (res.ok) setDetail(await res.json());
  }

  useEffect(() => {
    if (token) fetchCalls();
  }, [token]);

  useEffect(() => {
    if (selectedId) fetchDetail(selectedId);
  }, [selectedId]);

  // Poll while any call is processing
  useEffect(() => {
    const hasProcessing = calls.some((c) => c.status === 'processing');
    if (!token || !hasProcessing) return;
    const timer = setInterval(() => {
      fetchCalls();
      if (selectedId) fetchDetail(selectedId);
    }, 2500);
    return () => clearInterval(timer);
  }, [token, calls, selectedId]);

  async function uploadFile(file) {
    if (!file) return;
    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${API}/calls/upload`, {
        method: 'POST',
        headers,
        body: form,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      await fetchCalls();
      setSelectedId(data.call_id);
    } catch (err) {
      alert(err.message);
    } finally {
      setUploading(false);
    }
  }

  function jumpToSegment(segId) {
    setHighlightedSeg(segId);
    const el = segRefs.current[segId];
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    setTimeout(() => setHighlightedSeg(null), 2600);
  }

  if (!token) {
    return (
      <div className="auth-shell">
        <form className="auth-card" onSubmit={handleAuth}>
          <div className="brand-mark">
            <span className="brand-dot" />
            <h1>Elysia</h1>
            <span className="brand-sub">v1.0</span>
          </div>

          <div className="auth-tabs">
            <button type="button" className={authMode === 'login' ? 'active' : ''} onClick={() => setAuthMode('login')}>
              Sign in
            </button>
            <button type="button" className={authMode === 'register' ? 'active' : ''} onClick={() => setAuthMode('register')}>
              Create account
            </button>
          </div>

          {authErr && <div className="error-banner">{authErr}</div>}

          <div className="field">
            <label>Email</label>
            <input type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="test@elysia.ai" />
          </div>
          <div className="field">
            <label>Password</label>
            <input type="password" required minLength={6} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="••••••••" />
          </div>

          <button className="btn-primary" disabled={authBusy}>
            {authBusy ? 'Please wait...' : authMode === 'login' ? 'Sign in' : 'Create account'}
          </button>
        </form>
      </div>
    );
  }

  const r = detail?.result;

  return (
    <div className="workspace">
      <aside className="sidebar">
        <div className="sidebar-head">
          <div className="brand-mark">
            <span className="brand-dot" />
            <h1>Elysia</h1>
          </div>
          <button className="btn-ghost" onClick={logout}>Sign out</button>
        </div>

        <div
          className={`upload-box ${dragOver ? 'drag' : ''}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragOver(false);
            uploadFile(e.dataTransfer.files?.[0]);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,.mp3,.m4a,.flac,.ogg,.webm"
            hidden
            onChange={(e) => uploadFile(e.target.files?.[0])}
          />
          <div className="upload-title">{uploading ? 'Uploading audio...' : 'Upload call recording'}</div>
          <div className="upload-hint">WAV · MP3 · M4A · max 25 MB</div>
        </div>

        <div className="section-label">Call History ({calls.length})</div>
        <div className="call-list">
          {calls.map((c) => (
            <button
              key={c.id}
              className={`call-item ${c.id === selectedId ? 'active' : ''}`}
              onClick={() => setSelectedId(c.id)}
            >
              <div className="call-item-top">
                <span className="call-name">{c.file_name}</span>
                {c.status === 'processing' ? (
                  <span className="pill processing"><span className="pulse-dot" />running</span>
                ) : c.status === 'failed' ? (
                  <span className="pill failed">failed</span>
                ) : (
                  <span className={`pill ${c.risk_level || 'low'}`}>{c.risk_score?.toFixed(0)}</span>
                )}
              </div>
              <div className="call-meta">{new Date(c.created_at).toLocaleString()}</div>
            </button>
          ))}
        </div>
      </aside>

      <main className="main">
        {!detail ? (
          <div className="empty-state">
            <div>
              <h2>No call selected</h2>
              <p>Upload a customer support recording on the left to run Whisper + DistilBERT + RAG analysis.</p>
            </div>
          </div>
        ) : detail.status === 'processing' ? (
          <div className="empty-state">
            <div>
              <h2><span className="pulse-dot" />Analyzing {detail.file_name}...</h2>
              <p>Running Whisper transcription, per-turn intent &amp; emotion models, and Gemini policy report.</p>
            </div>
          </div>
        ) : detail.status === 'failed' ? (
          <div className="error-banner">Pipeline failed: {detail.error}</div>
        ) : r ? (
          <div className="detail-wrap">
            <div className="detail-header">
              <div>
                <div className="detail-title">{detail.file_name}</div>
                <div className="detail-sub">
                  <span>DURATION {r.metadata.duration_sec}s</span>
                  <span>WHISPER {r.inference_time_sec}s</span>
                  <span>DIARIZATION {r.diarization_method}</span>
                </div>
              </div>
              <span className={`pill ${r.risk_summary.level}`}>{r.risk_summary.level} risk</span>
            </div>

            <div className="metrics-grid">
              <div className="card">
                <div className="card-title">Call Risk Score</div>
                <RiskGauge score={r.risk_summary.score} level={r.risk_summary.level} />
                <ul className="factor-list">
                  {r.risk_summary.factors.map((f, i) => <li key={i}>{f}</li>)}
                </ul>
              </div>

              <div className="card">
                <div className="card-title">Executive Report · Gemini</div>
                {r.report.churn_warning && <div className="churn-flag">CHURN WARNING DETECTED</div>}
                <p className="summary-text">{r.report.summary}</p>
                <div className="card-title" style={{ marginTop: 14 }}>Recommended Actions</div>
                <ol className="actions-list">
                  {r.report.recommended_actions.map((a, i) => <li key={i}>{a}</li>)}
                </ol>
              </div>
            </div>

            <div className="content-grid">
              <div className="card">
                <div className="card-title">Annotated Transcript ({r.segments.length} turns)</div>
                {r.segments.map((s) => (
                  <div
                    key={s.segment_id}
                    ref={(el) => { segRefs.current[s.segment_id] = el; }}
                    className={`turn ${highlightedSeg === s.segment_id ? 'highlighted' : ''}`}
                  >
                    <div className="turn-head">
                      <span className={`speaker-tag ${s.speaker}`}>
                        #{s.segment_id} · {s.speaker}
                      </span>
                      <span className="turn-time">{s.start.toFixed(2)}s → {s.end.toFixed(2)}s</span>
                    </div>
                    <div className="turn-text">{s.text}</div>
                    {s.nlp && (
                      <div className="nlp-strip">
                        <span className="chip">intent: {s.nlp.intent} ({s.nlp.intent_conf})</span>
                        <span className="chip">emotion: {s.nlp.emotion} (neg {s.nlp.neg_emotion_prob})</span>
                        <span className="chip">turn risk: {s.nlp.turn_risk}</span>
                      </div>
                    )}
                  </div>
                ))}
              </div>

              <div className="card">
                <div className="card-title">Grounded Evidence (click segment to jump)</div>
                {r.report.evidence.map((ev, i) => (
                  <div key={i} className="evidence-item">
                    <div className="evidence-claim">{ev.claim}</div>
                    <div className="cite-row">
                      {ev.segment_ids.map((sid) => (
                        <button key={sid} className="cite-btn" onClick={() => jumpToSegment(sid)}>
                          seg #{sid}
                        </button>
                      ))}
                      {ev.policy_ids.map((pid) => (
                        <span key={pid} className="chip">{pid}</span>
                      ))}
                    </div>
                  </div>
                ))}

                <div className="card-title" style={{ marginTop: 18 }}>Policy Compliance Notes</div>
                <p className="policy-note">{r.report.policy_compliance_notes}</p>
              </div>
            </div>
          </div>
        ) : null}
      </main>
    </div>
  );
}