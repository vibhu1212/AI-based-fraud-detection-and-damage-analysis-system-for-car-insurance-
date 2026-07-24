import { useState, useRef, useCallback, useEffect } from 'react'

interface PipelineResult {
  status: string
  total_time_ms: number
  modules_executed: string[]
  modules_failed: string[]
  quality_gate?: {
    passed: boolean
    blur_score: number
    exposure_score: number
    pii_found: boolean
    faces_detected: number
    plates_detected: number
  }
  vehicle_id?: {
    vehicle_type: string
    confidence: number
    display_name: string
  }
  parts?: Array<{
    name: string
    confidence: number
  }>
  damages?: Array<{
    damage_type: string
    part: string
    severity: string
    confidence: number
    area_percentage: number
  }>
  severity?: {
    severity_level: string
    severity_score: number
    damage_count: number
    total_area_percentage: number
  }
  depth_estimation?: {
    method: string
    max_deformation_depth_mm: number
    total_volume_cm3: number
    per_damage?: Array<{
      damage_type: string
      relative_depth_score: number
      relative_volume_score: number
    }>
  }
  cost?: {
    adjusted_total: number
    base_total: number
    parts_cost: number
    labor_cost: number
    severity_markup: number
    severity_markup_percent: number
    confidence_level: string
    cost_breakdown?: Array<{
      damage_type: string
      part: string
      total_cost: number
    }>
  }
  report?: {
    summary_text: string
    recommendations: string[]
    annotated_image_b64: string
    report_version: string
    decision?: string
    decision_reason?: string
    recommendation?: string
  }
}

const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000/api`

export default function PipelineTestMode() {
  const [isRunning, setIsRunning] = useState(false)
  const [result, setResult] = useState<PipelineResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [image, setImage] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [copied, setCopied] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  // ⚡ Bolt: Track preview URL to clean it up properly and prevent memory leaks
  const previewUrl = useRef<string | null>(null)

  // Cleanup object URLs on unmount
  useEffect(() => {
    return () => {
      if (previewUrl.current) URL.revokeObjectURL(previewUrl.current)
    }
  }, [])

  const handleKeyDown = (e: React.KeyboardEvent, action: () => void) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      action()
    }
  }

  const handleImageSelect = useCallback((file: File) => {
    setImage(file)
    setError(null)
    setResult(null)
    
    // ⚡ Bolt: Clean up previous URL if it exists
    if (previewUrl.current) {
      URL.revokeObjectURL(previewUrl.current)
    }

    // ⚡ Bolt: Use URL.createObjectURL instead of FileReader.readAsDataURL.
    // It's instantaneous, doesn't block the main thread, and avoids huge base64 strings in memory.
    const url = URL.createObjectURL(file)
    previewUrl.current = url
    setImagePreview(url)
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      handleImageSelect(file)
    }
  }, [handleImageSelect])

  const runPipeline = useCallback(async () => {
    if (!image) return
    
    setIsRunning(true)
    setError(null)
    setResult(null)

    try {
      const fd = new FormData()
      fd.append('files', image)
      
      const res = await fetch(`${API_BASE}/pipeline/run`, {
        method: 'POST',
        body: fd
      })

      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${res.statusText}`)
      }

      const data = await res.json()
      setResult(data)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Pipeline execution failed')
    } finally {
      setIsRunning(false)
    }
  }, [image])

  const handleCopy = useCallback(() => {
    if (result) {
      navigator.clipboard.writeText(JSON.stringify(result, null, 2))
      setCopied(true)
      setTimeout(() => setCopied(false), 2000)
    }
  }, [result])

  return (
    <div className="module-test-panel">
      <div className="page-header">
        <h2>🚀 Production Pipeline</h2>
        <p>Complete M0→M7 pipeline with enhanced modules, depth estimation, and AI-powered reports</p>
      </div>

      {/* Image Upload */}
      <div className="card">
        <div className="card-header">
          <h3>📤 Upload Vehicle Image</h3>
          {image && <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{image.name}</span>}
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: imagePreview ? '1fr 1fr' : '1fr', gap: 16, padding: 16 }}>
          <div
            role="button"
            tabIndex={0}
            aria-label="Upload image for pipeline"
            className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInput.current?.click()}
            style={{ padding: '40px 20px', cursor: 'pointer', minHeight: 200, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}
            onKeyDown={(e) => handleKeyDown(e, () => fileInput.current?.click())}
          >
            <div className="upload-icon" style={{ fontSize: 48 }}>📷</div>
            <h4 style={{ margin: '12px 0 4px' }}>{image ? `✅ ${image.name}` : 'Drop image here or click to upload'}</h4>
            <p style={{ fontSize: 12, color: 'var(--text-muted)', margin: 0 }}>
              Upload a car damage image for analysis
            </p>
            <input
              ref={fileInput}
              type="file"
              accept="image/*"
              style={{ display: 'none' }}
              onChange={(e) => e.target.files?.[0] && handleImageSelect(e.target.files[0])}
            />
          </div>
          
          {imagePreview && (
            <div style={{ border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden' }}>
              <img 
                src={imagePreview} 
                alt="Preview" 
                style={{ width: '100%', height: '100%', objectFit: 'contain', maxHeight: 300 }}
              />
            </div>
          )}
        </div>
        
        <div style={{ padding: '0 16px 16px', display: 'flex', gap: 12, alignItems: 'center' }}>
          <button
            className="btn btn-primary"
            onClick={(e) => {
              if (isRunning || !image) {
                e.preventDefault();
                return;
              }
              runPipeline();
            }}
            aria-disabled={isRunning || !image}
            aria-busy={isRunning}
            style={{ fontSize: 16, padding: '12px 24px' }}
            title={!image ? "Upload an image first to run the pipeline" : isRunning ? "Pipeline is currently running" : "Run full pipeline"}
          >
            {isRunning ? (
              <>
                <span className="loading-spinner" />
                Running Pipeline...
              </>
            ) : (
              <>▶ Run Complete Pipeline (M0→M7)</>
            )}
          </button>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            All modules: M0 (Quality) → M2 (Vehicle) → M3 (Parts) → M4 (Damage) → M5 (Depth) → M6 (Cost) → M7 (Report)
          </span>
        </div>
      </div>

      {/* Error Display */}
      {error && (
        <div className="card" style={{ borderLeft: '4px solid var(--error)', background: 'rgba(239, 68, 68, 0.1)' }}>
          <div style={{ padding: 16 }}>
            <h4 style={{ color: 'var(--error)', margin: '0 0 8px' }}>❌ Pipeline Error</h4>
            <p style={{ margin: 0, fontSize: 14 }}>{error}</p>
          </div>
        </div>
      )}

      {/* Results */}
      {result && (
        <>
          {/* Summary Metrics */}
          <div className="metrics-grid">
            <div className="metric-card">
              <div className="metric-value" style={{ color: result.status === 'success' ? 'var(--success)' : 'var(--warning)' }}>
                {result.status === 'success' ? '✅' : '⚠️'} {result.status.toUpperCase()}
              </div>
              <div className="metric-label">Pipeline Status</div>
            </div>
            <div className="metric-card">
              <div className="metric-value">{(result.total_time_ms / 1000).toFixed(1)}s</div>
              <div className="metric-label">Total Time</div>
            </div>
            <div className="metric-card">
              <div className="metric-value">{result.modules_executed?.length || 0}/7</div>
              <div className="metric-label">Modules Executed</div>
            </div>
            <div className="metric-card">
              <div className="metric-value" style={{ color: result.severity?.severity_level === 'severe' ? 'var(--error)' : result.severity?.severity_level === 'moderate' ? 'var(--warning)' : 'var(--success)' }}>
                {result.severity?.severity_level?.toUpperCase() || 'NONE'}
              </div>
              <div className="metric-label">Severity</div>
            </div>
          </div>

          {/* Annotated Image */}
          {result.report?.annotated_image_b64 && (
            <div className="card">
              <div className="card-header">
                <h3>🖼️ Annotated Damage Image</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  AI-generated damage overlay with severity indicators
                </span>
              </div>
              <div style={{ padding: 16 }}>
                <img 
                  src={`data:image/jpeg;base64,${result.report.annotated_image_b64}`}
                  alt="Annotated damage"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }}
                />
              </div>
            </div>
          )}

          {/* AI Summary & Recommendations */}
          {result.report && (
            <div className="card">
              <div className="card-header">
                <h3>🤖 AI-Powered Assessment</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Report v{result.report.report_version}
                </span>
              </div>
              <div style={{ padding: 16 }}>
                {/* Unified Claim Decision */}
                {(result.report.decision || result.report.recommendation) && (
                  <div style={{ 
                    marginBottom: 20, 
                    padding: 16, 
                    borderRadius: 8, 
                    background: result.report.decision === 'APPROVED' ? 'rgba(34, 197, 94, 0.1)' : result.report.decision === 'REJECTED' ? 'rgba(239, 68, 68, 0.1)' : 'rgba(251, 191, 36, 0.1)',
                    borderLeft: `4px solid ${result.report.decision === 'APPROVED' ? 'var(--success)' : result.report.decision === 'REJECTED' ? 'var(--error)' : 'var(--warning)'}`
                  }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 8 }}>
                      <h4 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: result.report.decision === 'APPROVED' ? 'var(--success)' : result.report.decision === 'REJECTED' ? 'var(--error)' : 'var(--warning)' }}>
                        ⚖️ CLAIM DECISION: {result.report.decision || 'PENDING'}
                      </h4>
                      {result.report.recommendation && (
                        <span style={{ 
                          fontSize: 11, 
                          fontWeight: 700, 
                          padding: '3px 8px', 
                          borderRadius: 4, 
                          background: 'rgba(255,255,255,0.15)',
                          color: 'var(--text-primary)',
                          border: '1px solid rgba(255,255,255,0.2)'
                        }}>
                          {result.report.recommendation.replace(/_/g, ' ')}
                        </span>
                      )}
                    </div>
                    {result.report.decision_reason && (
                      <p style={{ margin: 0, fontSize: 13, lineHeight: 1.5, opacity: 0.9 }}>
                        <strong>Reason:</strong> {result.report.decision_reason}
                      </p>
                    )}
                  </div>
                )}

                <div style={{ marginBottom: 20 }}>
                  <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 8, color: 'var(--text-secondary)' }}>
                    📝 Summary
                  </h4>
                  <p style={{ margin: 0, lineHeight: 1.6, fontSize: 14 }}>
                    {result.report.summary_text}
                  </p>
                </div>
                
                {result.report.recommendations && result.report.recommendations.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 8, color: 'var(--text-secondary)' }}>
                      💡 Recommendations
                    </h4>
                    <ul style={{ margin: 0, paddingLeft: 20, fontSize: 14, lineHeight: 1.8 }}>
                      {result.report.recommendations.map((rec, i) => (
                        <li key={i}>{rec}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Damage Details */}
          {result.damages && result.damages.length > 0 && (
            <div className="card">
              <div className="card-header">
                <h3>🔬 Damage Analysis</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  {result.damages.length} damage(s) detected · {result.severity?.total_area_percentage.toFixed(1)}% total area
                </span>
              </div>
              <div style={{ padding: 16 }}>
                <div style={{ display: 'grid', gap: 12 }}>
                  {result.damages.map((dmg, i) => (
                    <div key={i} style={{ 
                      padding: 12, 
                      border: '1px solid var(--border)', 
                      borderRadius: 8,
                      background: 'var(--bg-secondary)'
                    }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'start', marginBottom: 8 }}>
                        <div>
                          <h4 style={{ margin: '0 0 4px', fontSize: 14, fontWeight: 600 }}>
                            #{i + 1}: {dmg.damage_type} on {dmg.part}
                          </h4>
                          <div style={{ display: 'flex', gap: 8, fontSize: 12 }}>
                            <span style={{ 
                              padding: '2px 8px', 
                              borderRadius: 4, 
                              background: dmg.severity === 'severe' ? 'rgba(239, 68, 68, 0.2)' : dmg.severity === 'moderate' ? 'rgba(251, 191, 36, 0.2)' : 'rgba(34, 197, 94, 0.2)',
                              color: dmg.severity === 'severe' ? 'var(--error)' : dmg.severity === 'moderate' ? 'var(--warning)' : 'var(--success)'
                            }}>
                              {dmg.severity}
                            </span>
                            <span style={{ color: 'var(--text-muted)' }}>
                              {(dmg.confidence * 100).toFixed(1)}% confidence
                            </span>
                          </div>
                        </div>
                        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                          {dmg.area_percentage.toFixed(1)}% area
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Cost Breakdown */}
          {result.cost && (
            <div className="card">
              <div className="card-header">
                <h3>💰 Cost Estimation</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Confidence: {result.cost.confidence_level.toUpperCase()}
                </span>
              </div>
              <div style={{ padding: 16 }}>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 16, marginBottom: 20 }}>
                  <div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Parts Cost</div>
                    <div style={{ fontSize: 20, fontWeight: 600 }}>₹{result.cost.parts_cost.toLocaleString()}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Labor Cost</div>
                    <div style={{ fontSize: 20, fontWeight: 600 }}>₹{result.cost.labor_cost.toLocaleString()}</div>
                  </div>
                  <div>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>Severity Markup ({result.cost.severity_markup_percent}%)</div>
                    <div style={{ fontSize: 20, fontWeight: 600 }}>₹{result.cost.severity_markup.toLocaleString()}</div>
                  </div>
                  <div style={{ borderLeft: '2px solid var(--primary)', paddingLeft: 16 }}>
                    <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 4 }}>TOTAL ESTIMATE</div>
                    <div style={{ fontSize: 24, fontWeight: 700, color: 'var(--primary)' }}>₹{result.cost.adjusted_total.toLocaleString()}</div>
                  </div>
                </div>

                {result.cost.cost_breakdown && result.cost.cost_breakdown.length > 0 && (
                  <div>
                    <h4 style={{ fontSize: 14, fontWeight: 600, marginBottom: 12, color: 'var(--text-secondary)' }}>
                      Breakdown by Damage
                    </h4>
                    <div style={{ display: 'grid', gap: 8 }}>
                      {result.cost.cost_breakdown.map((item, i) => (
                        <div key={i} style={{ 
                          display: 'flex', 
                          justifyContent: 'space-between', 
                          padding: '8px 12px', 
                          background: 'var(--bg-secondary)', 
                          borderRadius: 6,
                          fontSize: 13
                        }}>
                          <span>{item.damage_type} on {item.part}</span>
                          <span style={{ fontWeight: 600 }}>₹{item.total_cost.toLocaleString()}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Module Details */}
          <div className="card">
            <div className="card-header">
              <h3>📊 Module Execution Details</h3>
            </div>
            <div style={{ padding: 16 }}>
              <div style={{ display: 'grid', gap: 12 }}>
                {/* M0 - Quality Gate */}
                {result.quality_gate && (
                  <div style={{ padding: 12, border: '1px solid var(--border)', borderRadius: 8 }}>
                    <h4 style={{ margin: '0 0 8px', fontSize: 14, fontWeight: 600 }}>
                      🔒 M0 — Quality Gate & PII Masking
                    </h4>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 8, fontSize: 12 }}>
                      <div>Status: <strong style={{ color: result.quality_gate.passed ? 'var(--success)' : 'var(--error)' }}>
                        {result.quality_gate.passed ? '✅ PASSED' : '❌ FAILED'}
                      </strong></div>
                      <div>Blur: <strong>{result.quality_gate.blur_score.toFixed(1)}</strong></div>
                      <div>Exposure: <strong>{result.quality_gate.exposure_score.toFixed(1)}</strong></div>
                      <div>PII: <strong>{result.quality_gate.pii_found ? `${result.quality_gate.faces_detected} faces, ${result.quality_gate.plates_detected} plates` : 'None'}</strong></div>
                    </div>
                  </div>
                )}

                {/* M2 - Vehicle ID */}
                {result.vehicle_id && (
                  <div style={{ padding: 12, border: '1px solid var(--border)', borderRadius: 8 }}>
                    <h4 style={{ margin: '0 0 8px', fontSize: 14, fontWeight: 600 }}>
                      🚗 M2 — Vehicle Identification
                    </h4>
                    <div style={{ fontSize: 12 }}>
                      Type: <strong>{result.vehicle_id.display_name || result.vehicle_id.vehicle_type}</strong> ({(result.vehicle_id.confidence * 100).toFixed(1)}% confidence)
                    </div>
                  </div>
                )}

                {/* M3 - Parts */}
                {result.parts && result.parts.length > 0 && (
                  <div style={{ padding: 12, border: '1px solid var(--border)', borderRadius: 8 }}>
                    <h4 style={{ margin: '0 0 8px', fontSize: 14, fontWeight: 600 }}>
                      🏷️ M3 — Part Segmentation
                    </h4>
                    <div style={{ fontSize: 12 }}>
                      {result.parts.length} parts detected: {result.parts.slice(0, 3).map(p => `${p.name} (${(p.confidence * 100).toFixed(0)}%)`).join(', ')}
                      {result.parts.length > 3 && ` +${result.parts.length - 3} more`}
                    </div>
                  </div>
                )}

                {/* M5 - Depth */}
                {result.depth_estimation && (
                  <div style={{ padding: 12, border: '1px solid var(--border)', borderRadius: 8 }}>
                    <h4 style={{ margin: '0 0 8px', fontSize: 14, fontWeight: 600 }}>
                      🌐 M5 — 3D Depth Estimation
                    </h4>
                    <div style={{ fontSize: 12 }}>
                      Method: <strong>{result.depth_estimation.method}</strong> · 
                      Relative depth scores computed for {result.depth_estimation.per_damage?.length || 0} damage(s)
                    </div>
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Raw JSON (collapsible) */}
          <details className="card">
            <summary style={{ padding: 16, cursor: 'pointer', fontWeight: 600, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span>📄 View Raw JSON Response</span>
              <button
                className="btn btn-secondary"
                onClick={(e) => {
                  e.preventDefault()
                  handleCopy()
                }}
                aria-live="polite"
                style={{ padding: '4px 8px', fontSize: 12 }}
              >
                {copied ? '✅ Copied!' : '📋 Copy JSON'}
              </button>
            </summary>
            <div className="json-viewer" style={{ maxHeight: 400, overflow: 'auto', padding: 16, fontSize: 12 }}>
              {JSON.stringify(result, null, 2)}
            </div>
          </details>
        </>
      )}
    </div>
  )
}
