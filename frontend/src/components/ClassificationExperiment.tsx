import { useState, useRef, useCallback, useEffect } from 'react'

const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000`

interface PipelineStatus {
  dataset_prepared: boolean
  num_classes: number
  checkpoints: Record<string, boolean>
  evaluation_done: boolean
  excel_done: boolean
  device: string
}

interface TopPred { class: string; probability: number }
interface ActiveClass { class: string; probability: number }
interface PartPrediction {
  name: string
  confidence: number
  yolo_name: string
  yolo_confidence: number
  bounding_box: number[]
  polygon?: number[][][]
  is_match: boolean
}
interface ModelPrediction {
  top_class: string
  top_probability: number
  top5: TopPred[]
  active_classes?: ActiveClass[]
  inference_ms: number
  overlay_image_b64?: string
  parts?: PartPrediction[]
  error?: string
}


interface OverallMetrics {
  accuracy: number
  macro_f1: number
  weighted_f1: number
  macro_precision: number
  macro_recall: number
}

interface PerClassMetric {
  precision: number
  recall: number
  f1: number
  support: number
}

type Tab = 'predict' | 'metrics' | 'confusion' | 'perclass' | 'compare'

const MODEL_META = {
  surveyor: { label: 'Surveyor Model', color: '#7c3aed', bg: 'rgba(124,58,237,0.12)', badge: 'Model A' },
  google:   { label: 'Google/Video Model', color: '#3b82f6', bg: 'rgba(59,130,246,0.12)', badge: 'Model B' },
  combined: { label: 'Combined Model', color: '#10b981', bg: 'rgba(16,185,129,0.12)', badge: 'Model C' },
}

export default function ClassificationExperiment() {
  const [tab, setTab] = useState<Tab>('predict')
  const [status, setStatus] = useState<PipelineStatus | null>(null)
  const [stats, setStats] = useState<any>(null)
  const [loadingStatus, setLoadingStatus] = useState(true)

  // Predict tab
  const [image, setImage] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [predicting, setPredicting] = useState(false)
  const [predictions, setPredictions] = useState<Record<string, ModelPrediction>>({})
  const [dragOver, setDragOver] = useState(false)
  const fileRef = useRef<HTMLInputElement>(null)

  // Per-class / compare tab
  const [selectedTag, setSelectedTag] = useState<'surveyor'|'google'|'combined'>('surveyor')
  const [perClassData, setPerClassData] = useState<Record<string, Record<string, PerClassMetric>>>({})
  const [comparative, setComparative] = useState<any>(null)
  const [splitMetrics, setSplitMetrics] = useState<any>(null)

  useEffect(() => {
    fetch(`${API_BASE}/api/classification/status`)
      .then(r => r.json())
      .then(d => { setStatus(d); setLoadingStatus(false) })
      .catch(() => setLoadingStatus(false))
    fetch(`${API_BASE}/api/classification/stats`)
      .then(r => r.json())
      .then(setStats)
      .catch(() => {})
    fetch(`${API_BASE}/api/classification/splits`)
      .then(r => r.json())
      .then(setSplitMetrics)
      .catch(() => {})
  }, [])

  // Load per-class data when switching to those tabs
  useEffect(() => {
    if (tab === 'perclass' || tab === 'compare') {
      for (const tag of ['surveyor','google','combined'] as const) {
        if (!perClassData[tag]) {
          fetch(`${API_BASE}/api/classification/per_class/${tag}`)
            .then(r => r.json())
            .then(d => setPerClassData(prev => ({ ...prev, [tag]: d.per_class || {} })))
            .catch(() => {})
        }
      }
    }
    if (tab === 'compare' && !comparative) {
      fetch(`${API_BASE}/api/classification/comparative`)
        .then(r => r.json())
        .then(setComparative)
        .catch(() => {})
    }
  }, [tab])

  const handleFile = useCallback((f: File) => {
    setImage(f)
    setPredictions({})
    const reader = new FileReader()
    reader.onload = e => setPreview(e.target?.result as string)
    reader.readAsDataURL(f)
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      handleFile(file)
    }
  }, [handleFile])

  const runPredict = useCallback(async () => {
    if (!image) return
    setPredicting(true)
    setPredictions({})
    const fd = new FormData()
    fd.append('file', image)
    try {
      const r = await fetch(`${API_BASE}/api/classification/predict?model=all`, { method: 'POST', body: fd })
      const d = await r.json()
      setPredictions(d.predictions || {})
    } catch (e) {
      console.error(e)
    }
    setPredicting(false)
  }, [image])

  const getOverall = (tag: string): OverallMetrics | null =>
    stats?.evaluation?.model_results?.[tag]?.overall || null

  const pct = (v: number) => `${(v * 100).toFixed(1)}%`

  // ────────────────────────────────────────
  return (
    <div className="module-test-panel">
      <div className="page-header">
        <h2>🔬 Classification Experiment – EfficientNet-B3</h2>
        <p>Three-model comparison: <strong>Surveyor (A)</strong> vs <strong>Google/Video (B)</strong> vs <strong>Combined (C)</strong> — trained on identical architecture, compared on 40 part classes.</p>
      </div>

      {/* Pipeline Status Banner */}
      {loadingStatus ? (
        <div className="card" style={{ padding: 16, marginBottom: 16 }}>
          <span className="loading-spinner" /> Loading pipeline status…
        </div>
      ) : status ? (
        <div className="card" style={{ padding: 16, marginBottom: 16 }}>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
            <StatusChip ok={status.dataset_prepared} label="Dataset Ready" />
            {(['surveyor','google','combined'] as const).map(t => (
              <StatusChip key={t} ok={status.checkpoints[t]} label={`${MODEL_META[t].label} Trained`} color={MODEL_META[t].color} />
            ))}
            <StatusChip ok={status.evaluation_done} label="Evaluated" />
            <StatusChip ok={status.excel_done} label="Excel Done" />
            <span style={{ fontSize: 11, color: 'var(--text-muted)', marginLeft: 'auto' }}>
              {status.num_classes} classes · {status.device}
            </span>
            {status.excel_done && (
              <a href={`${API_BASE}/api/classification/excel`} download
                style={{ padding: '6px 14px', background: 'var(--accent-green)', color: '#fff', borderRadius: 6, fontSize: 12, textDecoration: 'none', fontWeight: 600 }}>
                ⬇ Download Excel
              </a>
            )}
          </div>
        </div>
      ) : (
        <div className="card" style={{ padding: 16, marginBottom: 16, color: 'var(--accent-red)' }}>
          ⚠ Backend not reachable — ensure the FastAPI server is running and Step 1 has been executed.
        </div>
      )}

      {/* Tab Navigation */}
      <div style={{ display: 'flex', gap: 4, marginBottom: 16, borderBottom: '1px solid var(--border)', paddingBottom: 0 }}>
        {([
          ['predict', '⚡ Live Predict'],
          ['metrics', '📊 Overall Metrics'],
          ['perclass', '📋 Per-Class Metrics'],
          ['compare', '⚖ Comparison'],
          ['confusion', '🔢 Confusion Matrices'],
        ] as [Tab, string][]).map(([id, label]) => (
          <button key={id} onClick={() => setTab(id)}
            style={{
              padding: '8px 16px', border: 'none', cursor: 'pointer',
              background: tab === id ? 'var(--accent-purple)' : 'transparent',
              color: tab === id ? '#fff' : 'var(--text-secondary)',
              borderRadius: '6px 6px 0 0', fontWeight: tab === id ? 600 : 400, fontSize: 13,
              borderBottom: tab === id ? '2px solid var(--accent-purple)' : '2px solid transparent',
            }}>
            {label}
          </button>
        ))}
      </div>

      {/* ── TAB: PREDICT ─────────────────────── */}
      {tab === 'predict' && (
        <div>
          <div className="card" style={{ marginBottom: 16 }}>
            <div className="card-header"><h3>📤 Upload Image for Classification</h3></div>
            <div style={{ padding: 16, display: 'grid', gridTemplateColumns: preview ? '1.2fr 0.8fr' : '1fr', gap: 16 }}>
              <div
                className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
                onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
                onDragLeave={() => setDragOver(false)}
                onDrop={handleDrop}
                onClick={() => fileRef.current?.click()}
                style={{ padding: '40px 20px', cursor: 'pointer', textAlign: 'center', minHeight: 180,
                  display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}
              >
                <div style={{ fontSize: 40 }}>🔬</div>
                <h4 style={{ margin: '10px 0 4px' }}>{image ? `✅ ${image.name}` : 'Click or drop image here'}</h4>
                <p style={{ fontSize: 12, color: 'var(--text-muted)', margin: 0 }}>Runs through all 3 EfficientNet-B3 models simultaneously</p>
                <input ref={fileRef} type="file" accept="image/*" style={{ display: 'none' }}
                  onChange={e => e.target.files?.[0] && handleFile(e.target.files[0])} />
              </div>
              {preview && (
                <div style={{ border: '1px solid var(--border)', borderRadius: 10, overflow: 'hidden', background: '#000', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <img src={preview} alt="preview" style={{ maxWidth: '100%', maxHeight: 200, objectFit: 'contain' }} />
                </div>
              )}
            </div>
            <div style={{ padding: '0 16px 16px' }}>
              <button className="btn btn-primary" onClick={runPredict} disabled={predicting || !image}
                style={{ fontSize: 14, padding: '10px 24px' }}>
                {predicting ? <><span className="loading-spinner" /> Running…</> : '⚡ Run All 3 Models'}
              </button>
            </div>
          </div>

          {/* Prediction Results */}
          {(predicting || Object.keys(predictions).length > 0) && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: 16 }}>
              {(['surveyor','google','combined'] as const).map(tag => {
                const meta = MODEL_META[tag]
                const pred = predictions[tag]
                return (
                  <div key={tag} className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                    <div style={{ borderBottom: '1px solid var(--border)', paddingBottom: 10 }}>
                      <span className="status-badge ready" style={{ background: meta.bg, color: meta.color, marginBottom: 4 }}>{meta.badge}</span>
                      <h3 style={{ margin: 0, fontSize: 15, color: meta.color }}>{meta.label}</h3>
                    </div>
                    {predicting && !pred && (
                      <div style={{ padding: '30px 0', textAlign: 'center', color: 'var(--text-muted)' }}>
                        <span className="loading-spinner" /><br />Inferring…
                      </div>
                    )}
                    {pred?.error && <div style={{ color: 'var(--accent-red)', fontSize: 13 }}>❌ {pred.error}</div>}
                    {pred && !pred.error && (
                      <>
                        {/* Overlay Image */}
                        {pred.overlay_image_b64 ? (
                          <div style={{ position: 'relative', border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden', background: '#000', height: 180, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                            <img
                              src={`data:image/jpeg;base64,${pred.overlay_image_b64}`}
                              alt={`${meta.label} Overlay`}
                              style={{ width: '100%', height: '100%', objectFit: 'contain' }}
                            />
                          </div>
                        ) : (
                          <div style={{ border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden', background: '#000', height: 180, display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: 11 }}>
                            No overlay available
                          </div>
                        )}

                        {/* Top Whole-Image Prediction */}
                        <div style={{ background: meta.bg, borderRadius: 8, padding: 12, textAlign: 'center' }}>
                          <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>Top Class (Multi-Label)</div>
                          <div style={{ fontSize: 14, fontWeight: 700, color: meta.color, marginTop: 4, textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}>{pred.top_class}</div>
                          <div style={{ fontSize: 20, fontWeight: 800, marginTop: 2 }}>{pct(pred.top_probability)}</div>
                          <div style={{ fontSize: 10, color: 'var(--text-muted)' }}>{pred.inference_ms} ms</div>
                        </div>

                        {/* Active Classes (Multi-Label) */}
                        {pred.active_classes && pred.active_classes.length > 0 && (
                          <div>
                            <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                              Detected Classes ({pred.active_classes.length})
                            </div>
                            <div style={{ maxHeight: 120, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 4 }}>
                              {pred.active_classes.map((ac, i) => (
                                <div key={i} style={{ display: 'flex', justifyContent: 'space-between', padding: '4px 8px', background: 'var(--bg-secondary)', borderRadius: 4, fontSize: 11 }}>
                                  <span style={{ color: 'var(--text-primary)' }}>{ac.class}</span>
                                  <span style={{ fontWeight: 600, color: meta.color }}>{pct(ac.probability)}</span>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Classified Parts */}
                        {pred.parts && pred.parts.length > 0 && (
                          <div>
                            <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                              Classified Parts ({pred.parts.length})
                            </div>
                            <div style={{ maxHeight: 180, overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: 6, paddingRight: 4 }}>
                              {pred.parts.map((part, i) => (
                                <div key={i} style={{
                                  display: 'flex',
                                  flexDirection: 'column',
                                  padding: '8px 10px',
                                  background: 'var(--bg-secondary)',
                                  borderRadius: 6,
                                  border: `1px solid ${part.is_match ? 'rgba(16,185,129,0.2)' : 'rgba(245,158,11,0.2)'}`,
                                  fontSize: 12
                                }}>
                                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                                    <span style={{ fontWeight: 600, color: 'var(--text-primary)', textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap', maxWidth: '70%' }}>{part.name}</span>
                                    <span style={{ fontWeight: 700, color: meta.color }}>{pct(part.confidence)}</span>
                                  </div>
                                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 4, fontSize: 10, color: 'var(--text-muted)' }}>
                                    <span style={{ textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap', maxWidth: '60%' }}>YOLO: {part.yolo_name}</span>
                                    <span style={{
                                      background: part.is_match ? 'rgba(16,185,129,0.1)' : 'rgba(245,158,11,0.1)',
                                      color: part.is_match ? 'var(--accent-green)' : 'var(--accent-orange)',
                                      padding: '2px 6px',
                                      borderRadius: 4,
                                      fontSize: 9,
                                      fontWeight: 600
                                    }}>
                                      {part.is_match ? '✓ Match' : '⚠ Corrected'}
                                    </span>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {/* Top 5 list */}
                        <div>
                          <div style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Whole Image Top 5</div>
                          {pred.top5.map((t, i) => (
                            <div key={i} style={{ display: 'flex', justifyContent: 'space-between', padding: '5px 8px', background: i === 0 ? meta.bg : 'var(--bg-secondary)', borderRadius: 4, marginBottom: 3, fontSize: 12 }}>
                              <span style={{ textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap', maxWidth: '75%' }}>{t.class}</span>
                              <span style={{ fontWeight: 600, color: meta.color }}>{pct(t.probability)}</span>
                            </div>
                          ))}
                        </div>
                      </>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {/* ── TAB: OVERALL METRICS ─────────────── */}
      {tab === 'metrics' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
          {/* Retrained model banner */}
          {stats?.generated_at && (
            <div style={{ padding: '10px 16px', background: 'rgba(16,185,129,0.1)', border: '1px solid rgba(16,185,129,0.3)', borderRadius: 8, fontSize: 12, color: '#10b981', display: 'flex', alignItems: 'center', gap: 8 }}>
              ✅ <strong>Using retrained EfficientNet-B3 models</strong> — artifacts generated on {new Date(stats.generated_at).toLocaleString()}
            </div>
          )}

          {/* Full splits table (train/valid/test) */}
          {splitMetrics ? (
            <div className="card">
              <div className="card-header"><h3>📊 Train / Valid / Test Metrics (Retrained Models)</h3></div>
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                  <thead>
                    <tr>
                      {['Model','Split','Accuracy','Macro F1','Macro Recall','Macro Precision'].map((h,i) => (
                        <th key={h} style={{ padding: '10px 12px', background: i===0?'#374151':'#1f2937', color:'#fff', textAlign: i<=1?'left':'center', fontWeight:700, whiteSpace:'nowrap' }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {(['surveyor','google','combined'] as const).flatMap((tag, ti) =>
                      ['train','valid','test'].map((split, si) => {
                        const m = splitMetrics[tag]?.[split]
                        if (!m) return null
                        const meta = MODEL_META[tag]
                        const isBest = (v: number) => {
                          const vals = ['surveyor','google','combined'].map(t => splitMetrics[t]?.[split]?.accuracy || 0)
                          return v === Math.max(...vals) && split !== 'train'
                        }
                        return (
                          <tr key={`${tag}-${split}`} style={{ background: si%2===0 ? `${meta.bg}` : 'transparent', borderLeft: si===0 ? `3px solid ${meta.color}` : '3px solid transparent' }}>
                            {si === 0 ? (
                              <td rowSpan={3} style={{ padding: '10px 12px', fontWeight:700, color: meta.color, verticalAlign:'top', borderRight:'1px solid var(--border)' }}>
                                <span className="status-badge" style={{ background: meta.bg, color: meta.color }}>{meta.badge}</span><br/>
                                <span style={{fontSize:11}}>{meta.label}</span>
                              </td>
                            ) : null}
                            <td style={{ padding: '8px 12px', fontWeight:500, color:'var(--text-secondary)', fontSize:12 }}>
                              {split === 'train' ? '🏋 Train' : split === 'valid' ? '🔎 Valid' : '🧪 Test'}
                            </td>
                            <td style={{ padding:'8px 12px', textAlign:'center', fontWeight: isBest(m.accuracy)?700:400, color: split==='train'?'var(--text-secondary)':m.accuracy>0.75?'#10b981':m.accuracy>0.6?'#f59e0b':'#ef4444' }}>
                              {(m.accuracy*100).toFixed(2)}%{isBest(m.accuracy)?' 🏆':''}
                            </td>
                            <td style={{ padding:'8px 12px', textAlign:'center', color:'var(--text-primary)' }}>{(m.macro_f1*100).toFixed(2)}%</td>
                            <td style={{ padding:'8px 12px', textAlign:'center', color:'var(--text-secondary)' }}>{(m.macro_recall*100).toFixed(2)}%</td>
                            <td style={{ padding:'8px 12px', textAlign:'center', color:'var(--text-secondary)' }}>{(m.macro_precision*100).toFixed(2)}%</td>
                          </tr>
                        )
                      }).filter(Boolean)
                    )}
                  </tbody>
                </table>
              </div>
              <div style={{ padding:'8px 16px 12px', fontSize:11, color:'var(--text-muted)' }}>
                ⚡ Train = in-sample (expected to be high). Valid/Test = held-out splits — primary quality indicators.
              </div>
            </div>
          ) : (
            <div className="card" style={{ padding: 24, color: 'var(--text-muted)' }}>Loading split metrics…</div>
          )}

          {/* Classic test-set comparison table */}
          <div className="card">
            <div className="card-header"><h3>🏆 Test Set Head-to-Head Comparison</h3></div>
            {!stats?.evaluation ? (
              <div style={{ padding: 24, color: 'var(--text-muted)' }}>No evaluation results found — run the pipeline first.</div>
            ) : (
              <div style={{ overflowX: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
                  <thead>
                    <tr>
                      {['Metric','Surveyor (A)','Google (B)','Combined (C)'].map((h, i) => (
                        <th key={h} style={{ padding: '10px 14px', background: i===0?'#374151':i===1?MODEL_META['surveyor'].color:i===2?MODEL_META['google'].color:MODEL_META['combined'].color,
                          color: '#fff', textAlign: i===0?'left':'center', fontWeight: 700 }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      ['Accuracy', 'accuracy'],
                      ['Macro Precision', 'macro_precision'],
                      ['Macro Recall', 'macro_recall'],
                      ['Macro F1', 'macro_f1'],
                      ['Weighted F1', 'weighted_f1'],
                    ].map(([label, key], ri) => {
                      const vals = ['surveyor','google','combined'].map(t => getOverall(t)?.[key as keyof OverallMetrics] || 0)
                      const maxVal = Math.max(...vals)
                      return (
                        <tr key={key} style={{ background: ri%2===0?'var(--bg-secondary)':'transparent' }}>
                          <td style={{ padding: '9px 14px', fontWeight: 600 }}>{label}</td>
                          {vals.map((v, ci) => (
                            <td key={ci} style={{ padding: '9px 14px', textAlign: 'center',
                              color: v === maxVal ? '#10b981' : 'var(--text-primary)', fontWeight: v===maxVal?700:400 }}>
                              {pct(v)}{v === maxVal ? ' 🏆' : ''}
                            </td>
                          ))}
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── TAB: PER-CLASS METRICS ───────────── */}
      {tab === 'perclass' && (
        <div className="card">
          <div className="card-header" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
            <h3>📋 Per-Class Metrics</h3>
            <div style={{ display: 'flex', gap: 6 }}>
              {(['surveyor','google','combined'] as const).map(t => (
                <button key={t} onClick={() => setSelectedTag(t)}
                  style={{ padding: '5px 12px', borderRadius: 6, border: 'none', cursor: 'pointer', fontSize: 12, fontWeight: 600,
                    background: selectedTag===t ? MODEL_META[t].color : 'var(--bg-secondary)',
                    color: selectedTag===t ? '#fff' : 'var(--text-secondary)' }}>
                  {MODEL_META[t].badge}
                </button>
              ))}
            </div>
          </div>
          {!perClassData[selectedTag] ? (
            <div style={{ padding: 24, color: 'var(--text-muted)' }}><span className="loading-spinner" /> Loading…</div>
          ) : (
            <div style={{ overflowX: 'auto', maxHeight: 520, overflowY: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                <thead style={{ position: 'sticky', top: 0, zIndex: 1 }}>
                  <tr>
                    {['Class','Precision','Recall','F1','Support'].map((h, i) => (
                      <th key={h} style={{ padding: '8px 12px', background: MODEL_META[selectedTag].color, color:'#fff',
                        textAlign: i===0?'left':'center' }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(perClassData[selectedTag]).map(([cls, d], ri) => (
                    <tr key={cls} style={{ background: ri%2===0?'var(--bg-secondary)':'transparent' }}>
                      <td style={{ padding: '7px 12px', fontWeight: 500 }}>{cls}</td>
                      <td style={{ padding: '7px 12px', textAlign: 'center', color: d.precision > 0.5 ? '#10b981' : d.precision > 0.3 ? '#f59e0b' : 'var(--accent-red)' }}>{pct(d.precision)}</td>
                      <td style={{ padding: '7px 12px', textAlign: 'center', color: d.recall > 0.5 ? '#10b981' : d.recall > 0.3 ? '#f59e0b' : 'var(--accent-red)' }}>{pct(d.recall)}</td>
                      <td style={{ padding: '7px 12px', textAlign: 'center', fontWeight: 600, color: d.f1 > 0.5 ? '#10b981' : d.f1 > 0.3 ? '#f59e0b' : 'var(--accent-red)' }}>{pct(d.f1)}</td>
                      <td style={{ padding: '7px 12px', textAlign: 'center', color: 'var(--text-muted)' }}>{d.support}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* ── TAB: COMPARISON ──────────────────── */}
      {tab === 'compare' && (
        <div>
          {comparative?.analysis && (
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit,minmax(220px,1fr))', gap: 12, marginBottom: 16 }}>
              {[
                { label: '🏆 Best Model', value: comparative.analysis.best_model_by_macro_f1, color: '#10b981' },
                { label: '⚠ Weakest Model', value: comparative.analysis.worst_model_by_macro_f1, color: '#ef4444' },
                { label: '📉 Hard Classes', value: `${comparative.analysis.consistently_difficult_classes?.length || 0} classes`, color: '#f59e0b' },
                { label: '📈 Improved by Combined', value: `${comparative.analysis.improved_by_combined_dataset?.length || 0} classes`, color: '#7c3aed' },
              ].map(({ label, value, color }) => (
                <div key={label} className="card" style={{ padding: 14, textAlign: 'center' }}>
                  <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>{label}</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color, marginTop: 4, textTransform: 'capitalize' }}>{value}</div>
                </div>
              ))}
            </div>
          )}

          <div className="card">
            <div className="card-header"><h3>⚖ Per-Class F1 Comparison</h3></div>
            {!comparative?.per_class_comparison ? (
              <div style={{ padding: 24, color: 'var(--text-muted)' }}><span className="loading-spinner" /> Loading…</div>
            ) : (
              <div style={{ overflowX: 'auto', maxHeight: 500, overflowY: 'auto' }}>
                <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
                  <thead style={{ position: 'sticky', top: 0 }}>
                    <tr>
                      {['Class','Surveyor F1','Google F1','Combined F1','Best','Δ (C-A)'].map((h, i) => (
                        <th key={h} style={{ padding: '8px 10px', background: ['#374151','#7c3aed','#3b82f6','#10b981','#f59e0b','#6b7280'][i], color:'#fff', textAlign: i===0?'left':'center' }}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(comparative.per_class_comparison).map(([cls, d]: any, ri) => {
                      const vals = [d.surveyor?.f1||0, d.google?.f1||0, d.combined?.f1||0]
                      const best = Math.max(...vals)
                      const delta = vals[2] - vals[0]
                      return (
                        <tr key={cls} style={{ background: ri%2===0?'var(--bg-secondary)':'transparent' }}>
                          <td style={{ padding: '6px 10px', fontWeight: 500 }}>{cls}</td>
                          {vals.map((v, ci) => (
                            <td key={ci} style={{ padding: '6px 10px', textAlign: 'center', fontWeight: v===best?700:400, color: v===best?['#7c3aed','#3b82f6','#10b981'][ci]:'var(--text-primary)' }}>
                              {pct(v)}{v===best?' ★':''}
                            </td>
                          ))}
                          <td style={{ padding:'6px 10px', textAlign:'center', fontWeight:700 }}>{pct(best)}</td>
                          <td style={{ padding:'6px 10px', textAlign:'center', color: delta>0?'#10b981':delta<0?'#ef4444':'var(--text-muted)', fontWeight:600 }}>
                            {delta>0?'+':''}{pct(delta)}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* ── TAB: CONFUSION MATRICES ──────────── */}
      {tab === 'confusion' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
          {(['surveyor','google','combined'] as const).map(tag => (
            <div key={tag} className="card">
              <div className="card-header">
                <h3 style={{ color: MODEL_META[tag].color }}>{MODEL_META[tag].badge} – {MODEL_META[tag].label} Confusion Matrix</h3>
              </div>
              <div style={{ padding: 16, textAlign: 'center' }}>
                <img src={`${API_BASE}/api/classification/confusion/${tag}`} alt={`${tag} confusion matrix`}
                  style={{ maxWidth: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
                  onError={e => { (e.target as HTMLImageElement).style.display = 'none' }} />
                <p style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 8 }}>
                  Row-normalised. Bright diagonal = good classification. Run Step 3 to generate.
                </p>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

function StatusChip({ ok, label, color = '#10b981' }: { ok: boolean; label: string; color?: string }) {
  return (
    <span style={{
      padding: '4px 10px', borderRadius: 20, fontSize: 11, fontWeight: 600,
      background: ok ? `${color}20` : 'rgba(239,68,68,0.12)',
      color: ok ? color : '#ef4444',
      border: `1px solid ${ok ? color : '#ef4444'}40`,
    }}>
      {ok ? '✓' : '✗'} {label}
    </span>
  )
}
