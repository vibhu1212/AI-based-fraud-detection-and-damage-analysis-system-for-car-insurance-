import { useState, useRef, useCallback } from 'react'
import M5PipelineSection from './M5PipelineSection'
import M6CostRenderer from '../../../modules/m6_icve_pricing/frontend/M6CostRenderer'
import OverlayInspector from './OverlayInspector'

export interface PipelineResult {
  status: string
  message?: string
  total_time_ms: number
  modules_requested?: string[]
  modules_executed: string[]
  modules_skipped: string[]
  modules_failed: string[]
  errors: string[]
  quality_gate?: {
    passed: boolean
    quality_decision?: string
    quality_score_type?: string
    blur_score: number | null
    exposure_score: number | null
    pii_found: boolean
    faces_detected: number
    plates_detected: number
    faces_blurred: number
    plates_blurred: number
    damage_aware: boolean
    face_detector_available?: boolean
    plate_detector_available?: boolean
    pii_redaction_status?: string
    pii_redaction_coverage_verified?: boolean
    redacted_image_b64: string
    status: string
    // IQA fields from validate_photo()
    quality_score?: number
    brisque?: number
    niqe?: number
    sharpness?: number
    vehicle_coverage_pct?: number
    night_score?: number
    color_score?: number
    jpeg_quality?: number
    failure_reasons?: string[]
    rejection_code?: string
    user_message?: string
    inference_time_ms?: number
  }
  fraud_analysis?: {
    fraud_score: number
    fraud_probability?: null
    score_semantics?: string
    fraud_type: string
    method: string
    evidence_quality: string
    ela_image_b64: string
    exif_valid: boolean
    exif_anomalies: string[]
    exif_warnings: string[]
    decision_factors: {
      heuristic_score: number
      ela_score: number
      model_signal: number | null
      metadata_risk: number
    }
  }
  vehicle_id?: {
    vehicle_type: string
    confidence: number | null
    display_name: string
    raw_class: string
    status?: string
    needs_review?: boolean
  }
  parts?: Array<{
    name: string
    confidence: number
    bounding_box: number[]
    polygon: number[][]
  }>
  damages?: Array<{
    damage_type: string
    damage_class: string
    damage_index: number
    part: string
    part_name: string
    severity: string
    severity_score: number
    confidence: number
    area_percentage: number
    bounding_box: number[]
    polygon: number[][]
  }>
  severity?: {
    severity_level: string
    severity_score: number
    total_damages: number
    total_area_percentage: number
    has_critical_damage: boolean
    max_damage_score: number
    avg_damage_score: number
  }
  depth_estimation?: {
    status: string
    method: string
    vehicle_level_internal_damage_risk: number
    has_internal_damage_detected?: boolean
    binary_classification?: {
      has_internal_damage: boolean
      label: string
      threshold: number
      confidence: number
    }
    num_damages_analyzed: number
    // ── M5 v4 measurement contract (plan §10) ───────────────────────────
    // A magnitude is only meaningful together with its grade, its 95 %
    // interval and the depth source that produced it. Anything that can be
    // undefined here was genuinely absent from the response, not defaulted.
    depth_source?: string
    measurement_grade?: string
    measurement_warnings?: string[]
    max_deformation_depth_mm?: number
    max_deformation_interval_mm?: number[] | null
    total_volume_cm3?: number
    num_damages_measured?: number
    active_methods?: string[]
    scale_source?: string
    focal_length_px?: number | null
    scale_factor_m_per_px?: number | null
    inference_time_ms?: number
    /** per-stage wall clock inside M5; `depth_total` is a subtotal of its parts */
    stage_timings_ms?: Record<string, number>
    per_damage?: Array<{
      damage_index: number
      damage_type: string
      part: string
      grade: string
      published: boolean
      deformation_depth_mm: number
      interval_mm: number[] | null
      damage_volume_cm3: number
      affected_area_mm2: number
      num_pixels: number
      num_reference_pixels: number
      confidence: number
      warnings: string[]
      cross_section_profile?: Array<Record<string, unknown>>
    }>
    depth_map_b64?: string
    depth_overlay_b64?: string
    depth_overlay_30_b64?: string
    sidebyside_b64?: string
    depth_contours_b64?: string
    depth_heatmap_annotated_b64?: string
    analyses: Array<{
      damage_index: number
      damage_type: string
      part_name: string
      confidence: number
      /** M5 ROI in source-image pixels; falls back to the M4 bbox */
      bbox?: number[]
      polygon?: number[][]
      measurement_grade?: string
      depth_analysis?: {
        relative_depth?: number
        depth_range_mm?: number[] | null
        deformation_area_pct?: number
        surface_deformation_score?: number
        baseline_deviation_mm?: number
        local_curvature?: number
        published?: boolean
      }
      internal_damage_probability?: number
      risk_level?: string
      reasoning_factors?: string[]
      baseline_deviation_mm?: number
      local_curvature?: number
      deformation_area_pct?: number
      uncertainty_score?: number
      internal_damage_prediction?: {
        probability: number
        has_internal_damage?: boolean
        binary_label?: string
        risk_level: string
        reasoning_factors: string[]
      }
      possible_internal_components: string[]
      uncertainty: { overall: number }
      /** per-region reasons the magnitude was withheld (or flagged) */
      warnings?: string[]
    }>
  }
  cost?: {
    status?: string
    estimate_status?: string
    claim_settlement_ready?: boolean
    reason?: string
    total_cost?: number | null
    adjusted_total?: number | null
    base_total?: number | null
    parts_cost?: number | null
    labor_cost?: number | null
    severity_markup?: number | null
    severity_markup_percent?: number | null
    internal_damage_markup?: number | null
    internal_damage_markup_percent?: number | null
    internal_damage_risk?: number | null
    confidence_level?: string
    severity_level?: string
    notes?: string[]
    cost_breakdown?: Array<{
      damage_type: string
      part: string
      confidence?: number
      area_percentage?: number
      base_cost?: number
      parts_cost?: number
      labor_cost?: number
      total_cost?: number | null
      status?: string
    }>
  }
  report?: {
    summary_text: string
    recommendations: string[]
    annotated_image_b64: string
    report_version: string
    decision: string
    decision_reason: string
    recommendation: string
    generated_at: string
    report_json: Record<string, unknown>
  }
}

const API_BASE = '/api'

function parsePipelineResponse(payload: unknown): PipelineResult {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    throw new Error('The backend returned an invalid assessment response. Check the backend log and retry.')
  }

  const body = payload as Record<string, unknown>
  const status = typeof body.status === 'string' ? body.status : 'unknown'
  const message = typeof body.message === 'string' ? body.message : ''
  if (status === 'error' || status === 'busy') {
    throw new Error(message || (status === 'busy'
      ? 'Another assessment is still running. Wait for it to finish, then retry.'
      : 'The assessment did not complete. Check the backend log and retry.'))
  }
  if (!Array.isArray(body.modules_executed)) {
    throw new Error(message || 'The backend response is incomplete. Check the backend log and retry.')
  }

  return {
    ...body,
    status,
    total_time_ms: typeof body.total_time_ms === 'number' ? body.total_time_ms : 0,
    modules_requested: Array.isArray(body.modules_requested) ? body.modules_requested as string[] : [],
    modules_executed: body.modules_executed as string[],
    modules_skipped: Array.isArray(body.modules_skipped) ? body.modules_skipped as string[] : [],
    modules_failed: Array.isArray(body.modules_failed) ? body.modules_failed as string[] : [],
    errors: Array.isArray(body.errors) ? body.errors as string[] : [],
  } as PipelineResult
}

const SEVERITY_COLORS: Record<string, string> = {
  severe: 'var(--error)',
  moderate: 'var(--warning)',
  minor: 'rgba(34, 197, 94, 1)',
  negligible: 'var(--text-muted)',
  none: 'var(--text-muted)',
}

function Badge({ children, color }: { children: React.ReactNode; color: string }) {
  return (
    <span style={{
      padding: '2px 8px', borderRadius: 4, fontSize: 11, fontWeight: 600,
      background: `${color}22`, color, border: `1px solid ${color}44`,
    }}>{children}</span>
  )
}

function MetricRow({ label, value, unit }: { label: string; value: string | number; unit?: string }) {
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, padding: '3px 0' }}>
      <span style={{ color: 'var(--text-muted)' }}>{label}</span>
      <span style={{ fontWeight: 600 }}>{value}{unit || ''}</span>
    </div>
  )
}

function ModuleCard({ icon, title, subtitle, children }: {
  icon: string; title: string; subtitle?: string; children: React.ReactNode
}) {
  return (
    <div style={{
      padding: 16, border: '1px solid var(--border)', borderRadius: 8,
      background: 'var(--bg-secondary)',
    }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <h4 style={{ margin: 0, fontSize: 14, fontWeight: 600 }}>{icon} {title}</h4>
        {subtitle && <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>{subtitle}</span>}
      </div>
      {children}
    </div>
  )
}

export default function PipelineTestMode() {
  const [isRunning, setIsRunning] = useState(false)
  const [result, setResult] = useState<PipelineResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [image, setImage] = useState<File | null>(null)
  const [privacyAcknowledged, setPrivacyAcknowledged] = useState(false)
  const [includeDepth, setIncludeDepth] = useState(false)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [copied, setCopied] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const handleKeyDown = (e: React.KeyboardEvent, action: () => void) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); action() }
  }

  const handleImageSelect = useCallback((file: File) => {
    setImage(file)
    setPrivacyAcknowledged(false)
    setError(null)
    setResult(null)
    if (imagePreview) URL.revokeObjectURL(imagePreview)
    setImagePreview(URL.createObjectURL(file))
  }, [imagePreview])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) handleImageSelect(file)
  }, [handleImageSelect])

  const runPipeline = useCallback(async () => {
    if (!image || !privacyAcknowledged) return
    setIsRunning(true)
    setError(null)
    setResult(null)
    try {
      const fd = new FormData()
      fd.append('files', image)
      const params = includeDepth
        ? '?modules=M0,M1,M2,M3,M4,M5,M6,M7'
        : ''
      const res = await fetch(`${API_BASE}/pipeline/run${params}`, { method: 'POST', body: fd })
      if (!res.ok) {
        let detail = ''
        try {
          const body = await res.json() as { detail?: string }
          detail = body.detail ?? ''
        } catch { /* Keep the HTTP status when the response is not JSON. */ }
        throw new Error(detail || `HTTP ${res.status}: ${res.statusText}`)
      }
      const payload: unknown = await res.json()
      setResult(parsePipelineResponse(payload))
    } catch (e: unknown) {
      const message = e instanceof Error ? e.message : 'Pipeline execution failed'
      setError(message === 'Failed to fetch'
        ? 'Could not reach the local analysis API. Check that ./start.sh is still running and that the backend is listening on port 8000.'
        : message)
    } finally {
      setIsRunning(false)
    }
  }, [image, includeDepth, privacyAcknowledged])

  const handleCopy = useCallback(() => {
    if (result) { navigator.clipboard.writeText(JSON.stringify(result, null, 2)); setCopied(true); setTimeout(() => setCopied(false), 2000) }
  }, [result])

  const piiImage = result?.quality_gate?.redacted_image_b64

  return (
    <div className="module-test-panel">
      <div className="page-header">
        <h2>New assessment</h2>
        <p>Submit one authorized vehicle image to prepare a reviewable M0–M7 evidence draft.</p>
      </div>

      {/* ── Image Upload ── */}
      <div className="card">
        <div className="card-header">
          <h3>Evidence image</h3>
          {image && <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{image.name}</span>}
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: imagePreview ? '1fr 1fr' : '1fr', gap: 16, padding: 16 }}>
          <div
            role="button" tabIndex={0} aria-label="Upload image"
            className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInput.current?.click()}
            style={{ padding: '40px 20px', cursor: 'pointer', minHeight: 200, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}
            onKeyDown={(e) => handleKeyDown(e, () => fileInput.current?.click())}
          >
            <div className="upload-icon" style={{ fontSize: 48 }}>📷</div>
            <h4 style={{ margin: '12px 0 4px' }}>{image ? image.name : 'Drop an image here or choose a file'}</h4>
            <p style={{ fontSize: 12, color: 'var(--text-muted)', margin: 0 }}>Vehicle damage image for full analysis</p>
            <input ref={fileInput} type="file" accept="image/*" style={{ display: 'none' }}
              onChange={(e) => e.target.files?.[0] && handleImageSelect(e.target.files[0])} />
          </div>
          {imagePreview && (
            <div style={{ border: '1px solid var(--border)', borderRadius: 8, overflow: 'hidden' }}>
              <img src={imagePreview} alt="Preview" style={{ width: '100%', height: '100%', objectFit: 'contain', maxHeight: 300 }} />
            </div>
          )}
        </div>
        <div style={{ padding: '0 16px 16px', display: 'flex', gap: 12, alignItems: 'center' }}>
          <button className="btn btn-primary" disabled={isRunning || !image || !privacyAcknowledged}
            onClick={(e) => { if (isRunning || !image || !privacyAcknowledged) { e.preventDefault(); return } runPipeline() }}
            style={{ fontSize: 16, padding: '12px 24px' }}>
            {isRunning ? <><span className="loading-spinner" /> Preparing evidence…</> : <>Run assessment</>}
          </button>
        </div>
        <div style={{ padding: '0 16px 16px', fontSize: 12, color: 'var(--text-muted)' }}>
          <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={includeDepth}
              onChange={(event) => setIncludeDepth(event.target.checked)}
              aria-label="Include optional M5 depth estimation"
            />
            <span>
              Include M5 depth estimation (optional). The first run may download a large external model and can take several minutes on CPU. Leave this off for the standard assessment.
            </span>
          </label>
        </div>
        <div style={{ margin: '0 16px 16px', padding: 12, border: '1px solid var(--border)', borderRadius: 6, fontSize: 12, lineHeight: 1.5 }}>
          <strong>Image privacy notice:</strong> the image may contain identifiable faces, number plates, and EXIF data such as capture time or location. This development route sends it to the configured local backend for assessment and does not save the upload. The browser keeps the preview and returned results in memory until cleared or reloaded. M0 redaction can miss personal data; inspect outputs before sharing. Do not use this route for live claims until institutional privacy, security, and retention arrangements are approved.
          <label style={{ display: 'flex', alignItems: 'flex-start', gap: 8, marginTop: 10, cursor: 'pointer' }}>
            <input
              type="checkbox"
              checked={privacyAcknowledged}
              onChange={(event) => setPrivacyAcknowledged(event.target.checked)}
              aria-label="Confirm authorization to submit this image for local assessment"
            />
            <span>I am authorized to submit this image for this local assessment and understand that redaction is not guaranteed.</span>
          </label>
        </div>
      </div>

      {error && (
        <div className="card" role="alert" style={{ borderLeft: '4px solid var(--error)', background: 'rgba(239, 68, 68, 0.1)' }}>
          <div style={{ padding: 16 }}>
            <h4 style={{ color: 'var(--error)', margin: '0 0 8px' }}>❌ Pipeline Error</h4>
            <p style={{ margin: 0, fontSize: 14 }}>{error}</p>
          </div>
        </div>
      )}

      {result && (
        <>
          {/* ── Summary Metrics ── */}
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
              <div className="metric-value">{result.modules_executed?.length || 0}/{result.modules_requested?.length ?? 7}</div>
              <div className="metric-label">Modules Executed (M5 optional)</div>
            </div>
            <div className="metric-card">
              <div className="metric-value" style={{ color: SEVERITY_COLORS[result.severity?.severity_level || 'none'] || 'var(--text-muted)' }}>
                {result.severity?.severity_level?.toUpperCase() || 'NONE'}
              </div>
              <div className="metric-label">Overall Severity</div>
            </div>
          </div>

          {(result.modules_executed.includes('M3') || result.modules_executed.includes('M4')) && (
            <div className="card">
              <div className="card-header"><h3>Vehicle part and damage annotations</h3><span style={{ fontSize: 13, color: 'var(--text-muted)' }}>Numbered outlines link to the list below</span></div>
              <div style={{ padding: 16 }}>
                <OverlayInspector
                  imageSrc={piiImage ? `data:image/jpeg;base64,${piiImage}` : imagePreview ?? undefined}
                  parts={result.parts as unknown as Array<Record<string, unknown>> ?? []}
                  damages={result.damages as unknown as Array<Record<string, unknown>> ?? []}
                  initialLayer="damage"
                />
              </div>
            </div>
          )}

          {/* ── PII-Redacted Image (M0) ── */}
          {piiImage && (
            <div className="card">
              <div className="card-header">
                <h3>🔒 PII-Redacted Image (M0)</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Redaction is not validated as complete. Review detector status and inspect this image before sharing.
                </span>
              </div>
              <div style={{ padding: 16 }}>
                <img src={`data:image/jpeg;base64,${piiImage}`} alt="PII-redacted"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />
                <div style={{ display: 'flex', gap: 16, marginTop: 8, fontSize: 12, color: 'var(--text-muted)' }}>
                  <span>👤 {result.quality_gate?.faces_blurred || 0} faces blurred</span>
                  <span>🚗 {result.quality_gate?.plates_blurred || 0} plates blurred</span>
                  {result.quality_gate?.damage_aware && <span>🩹 Damage-aware masking</span>}
                </div>
                <div role="status" style={{ marginTop: 8, fontSize: 12, color: 'var(--warning)' }}>
                  Privacy status: {result.quality_gate?.pii_redaction_status?.replace(/_/g, ' ') ?? 'not reported'}.
                  {' '}Coverage is not independently verified; inspect before sharing or retaining.
                </div>
              </div>
            </div>
          )}

          {/* ── Annotated Damage Image (M7) ── */}
          {result.report?.annotated_image_b64 && (
            <div className="card">
              <div className="card-header">
                <h3>🖼️ Annotated Damage Overlay (M7)</h3>
                <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Damage bounding boxes with severity colors
                </span>
              </div>
              <div style={{ padding: 16 }}>
                <img src={`data:image/jpeg;base64,${result.report.annotated_image_b64}`} alt="Annotated damage"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />
              </div>
            </div>
          )}

          {/* ── Per-Module Results ── */}
          <div className="card">
            <div className="card-header">
              <h3>📊 Module Results</h3>
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                Execution order: M0 → M1 → M2 → M3 → M4 → M5 → M6 → M7
              </span>
            </div>
            <div style={{ padding: 16, display: 'grid', gap: 16 }}>

              {/* ── M0: Quality Gate ── */}
              {result.quality_gate && (
                <ModuleCard icon="🔒" title="M0 — Quality Gate & PII Masking" subtitle={result.quality_gate.inference_time_ms ? `${result.quality_gate.inference_time_ms}ms` : result.quality_gate.status ?? ''}>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 8, fontSize: 12 }}>
                    <div>Image decode: <Badge color={result.quality_gate.passed ? SEVERITY_COLORS.minor : SEVERITY_COLORS.severe}>
                      {result.quality_gate.passed ? 'processable' : 'invalid'}
                    </Badge></div>
                    {result.quality_gate.quality_decision && (
                      <MetricRow label="Quality review" value={result.quality_gate.quality_decision.replace(/_/g, ' ')} />
                    )}
                    {result.quality_gate.quality_score_type && (
                      <MetricRow label="Score semantics" value={result.quality_gate.quality_score_type.replace(/_/g, ' ')} />
                    )}
                    {result.quality_gate.quality_score != null && (
                      <div>IQA Score: <Badge color={result.quality_gate.quality_score >= 60 ? SEVERITY_COLORS.minor : result.quality_gate.quality_score >= 40 ? SEVERITY_COLORS.moderate : SEVERITY_COLORS.severe}>
                        {result.quality_gate.quality_score.toFixed(1)}/100
                      </Badge></div>
                    )}
                    <MetricRow label="Exposure" value={result.quality_gate.exposure_score?.toFixed(1) ?? 'N/A'} />
                    <MetricRow label="Blur/Sharpness" value={result.quality_gate.sharpness != null ? result.quality_gate.sharpness.toFixed(1) : result.quality_gate.blur_score?.toFixed(1) ?? 'N/A'} />
                    {result.quality_gate.brisque != null && <MetricRow label="BRISQUE" value={`${result.quality_gate.brisque.toFixed(1)} (${result.quality_gate.brisque < 40 ? '✅ Good' : result.quality_gate.brisque < 70 ? '⚠️ Marginal' : '❌ Poor'})`} />}
                    {result.quality_gate.niqe != null && <MetricRow label="NIQE" value={`${result.quality_gate.niqe.toFixed(2)} (${result.quality_gate.niqe < 5 ? '✅ Excellent' : result.quality_gate.niqe < 10 ? '⚠️ OK' : '❌ Poor'})`} />}
                    {result.quality_gate.vehicle_coverage_pct != null && <MetricRow label="Vehicle Coverage" value={`${result.quality_gate.vehicle_coverage_pct.toFixed(1)}%`} />}
                    <MetricRow label="Faces" value={`${result.quality_gate.faces_detected} detected, ${result.quality_gate.faces_blurred} blurred`} />
                    <MetricRow label="Plates" value={`${result.quality_gate.plates_detected} detected, ${result.quality_gate.plates_blurred} blurred`} />
                    <MetricRow label="Damage-aware" value={result.quality_gate.damage_aware ? 'Yes' : 'No'} />
                  </div>
                  {result.quality_gate.user_message && (
                    <div style={{ marginTop: 8, padding: '6px 10px', background: 'rgba(239,68,68,0.1)', borderRadius: 6, fontSize: 12, color: 'var(--error, #ef4444)' }}>
                      💡 {result.quality_gate.user_message}
                    </div>
                  )}
                  {result.quality_gate.failure_reasons && result.quality_gate.failure_reasons.length > 0 && (
                    <div style={{ marginTop: 6, fontSize: 11, color: 'var(--warning, #f59e0b)' }}>
                      ⚠️ {result.quality_gate.failure_reasons.join(' · ')}
                    </div>
                  )}
                </ModuleCard>
              )}

              {/* ── M1: Image manipulation review ── */}
              {result.fraud_analysis && (
                <ModuleCard icon="🔍" title="M1 — Image Manipulation Review" subtitle={result.fraud_analysis.method}>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 8, fontSize: 12 }}>
                    <div>Authenticity review: <Badge color={SEVERITY_COLORS.moderate}>manual review only</Badge></div>
                    <MetricRow label="Heuristic signal (uncalibrated)" value={result.fraud_analysis.fraud_score.toFixed(3)} />
                    <MetricRow label="Type" value={result.fraud_analysis.fraud_type} />
                    <MetricRow label="Evidence" value={result.fraud_analysis.evidence_quality} />
                    <MetricRow label="EXIF" value={result.fraud_analysis.exif_valid ? 'Valid' : 'Missing/Invalid'} />
                    <MetricRow label="Heuristic" value={result.fraud_analysis.decision_factors.heuristic_score.toFixed(3)} />
                    <MetricRow label="ELA" value={result.fraud_analysis.decision_factors.ela_score.toFixed(3)} />
                    {result.fraud_analysis.decision_factors.model_signal != null && (
                      <MetricRow label="High-response pixel fraction" value={result.fraud_analysis.decision_factors.model_signal.toFixed(3)} />
                    )}
                  </div>
                  {result.fraud_analysis.exif_warnings.length > 0 && (
                    <div style={{ marginTop: 8, fontSize: 11, color: 'var(--warning)' }}>
                      ⚠️ {result.fraud_analysis.exif_warnings.join('; ')}
                    </div>
                  )}
                </ModuleCard>
              )}

              {/* ── M2: Vehicle ID ── */}
              {result.vehicle_id && (
                <ModuleCard icon="🚗" title="M2 — Vehicle Category" subtitle={result.vehicle_id.needs_review ? 'manual verification required' : 'model output; not independently calibrated'}>
                  <div style={{ fontSize: 13 }}>
                    <strong>{result.vehicle_id.display_name || result.vehicle_id.vehicle_type}</strong>
                    {result.vehicle_id.raw_class && <span style={{ marginLeft: 8, color: 'var(--text-muted)' }}>({result.vehicle_id.raw_class})</span>}
                    {result.vehicle_id.confidence != null && <MetricRow label="Model score (uncalibrated)" value={result.vehicle_id.confidence.toFixed(3)} />}
                  </div>
                </ModuleCard>
              )}

              {/* ── M3: Part Segmentation ── */}
              {(result.modules_executed.includes('M3') || result.modules_skipped.includes('M3')) && (
                <ModuleCard icon="🏷️" title="M3 — Part Segmentation" subtitle={result.modules_skipped.includes('M3') ? 'skipped' : `${result.parts?.length ?? 0} candidate parts`}>
                  {result.modules_skipped.includes('M3') ? (
                    <p style={{ margin: 0, fontSize: 12 }}>Car-part analysis was skipped because vehicle classification is unavailable, unsupported, or requires review.</p>
                  ) : result.parts?.length ? (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(160px, 1fr))', gap: 6 }}>
                      {result.parts.map((p, i) => (
                        <div key={i} style={{ fontSize: 12, padding: '4px 8px', background: 'var(--bg-primary)', borderRadius: 4, border: '1px solid var(--border)' }}>
                          <span style={{ fontWeight: 600 }}>{p.name}</span>
                          <span style={{ marginLeft: 6, color: 'var(--text-muted)' }}>score {p.confidence.toFixed(2)}</span>
                        </div>
                      ))}
                    </div>
                  ) : <p style={{ margin: 0, fontSize: 12 }}>No candidate parts were returned.</p>}
                </ModuleCard>
              )}

              {/* ── M4: Damage Analysis ── */}
              {(result.modules_executed.includes('M4') || result.modules_skipped.includes('M4')) && (
                <ModuleCard icon="🔬" title="M4 — Damage Detection & Analysis" subtitle={result.modules_skipped.includes('M4') ? 'skipped' : `${result.damages?.length ?? 0} candidate damage regions`}>
                  {result.modules_skipped.includes('M4') ? (
                    <p style={{ margin: 0, fontSize: 12 }}>Car-damage analysis was skipped because vehicle classification is unavailable, unsupported, or requires review.</p>
                  ) : result.damages?.length ? <div style={{ display: 'grid', gap: 8 }}>
                    {result.damages.map((dmg, i) => (
                      <div key={i} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', padding: '8px 12px', background: 'var(--bg-primary)', borderRadius: 6, border: '1px solid var(--border)', fontSize: 12 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <span style={{ fontWeight: 600 }}>#{i + 1}</span>
                          <Badge color={SEVERITY_COLORS[dmg.severity] || SEVERITY_COLORS.none}>{dmg.severity}</Badge>
                          <span><strong>{dmg.damage_class || dmg.damage_type}</strong> on <strong>{dmg.part}</strong></span>
                        </div>
                        <div style={{ display: 'flex', gap: 12, color: 'var(--text-muted)' }}>
                          <span>uncalibrated model score {dmg.confidence.toFixed(2)}</span>
                          <span>{dmg.area_percentage?.toFixed(1) ?? '0.0'}% area</span>
                        </div>
                      </div>
                    ))}
                  </div> : <p style={{ margin: 0, fontSize: 12 }}>No candidate damage regions were returned.</p>}
                </ModuleCard>
              )}

              {/* ── M5: Internal Damage Analysis ── */}
              {result.depth_estimation && (
                <ModuleCard
                  icon="🌐"
                  title="M5 — 3D Damage Depth Estimation"
                  subtitle={`Method: ${result.depth_estimation.method} · Source: ${result.depth_estimation.depth_source ?? 'n/a'} · Grade: ${result.depth_estimation.measurement_grade ?? 'UNAVAILABLE'}`}
                >
                  <M5PipelineSection result={result} />
                </ModuleCard>
              )}
              {!result.depth_estimation && result.modules_skipped.includes('M5') && (
                <ModuleCard icon="🌐" title="M5 — 3D Damage Depth Estimation" subtitle="deferred for this assessment">
                  <p style={{ margin: 0, fontSize: 12 }}>
                    M5 was not run. Enable the optional depth estimation setting before starting the assessment to request it.
                  </p>
                </ModuleCard>
              )}

              {/* ── M6: Cost Estimation ── */}
              {result.cost && (
                <ModuleCard icon="💰" title="M6 — Repair Cost Assessment" subtitle={result.cost.estimate_status ?? result.cost.status ?? 'status unavailable'}>
                  <M6CostRenderer out={{ ...result.cost, vehicle: result.vehicle_id }} />
                </ModuleCard>
              )}

              {/* ── M7: AI Report ── */}
              {result.report && (
                <ModuleCard icon="📝" title="M7 — AI Survey Report" subtitle={`v${result.report.report_version} · ${result.report.generated_at ? new Date(result.report.generated_at).toLocaleString() : ''}`}>
                  <p style={{ margin: '0 0 12px', fontSize: 12, color: 'var(--warning)' }}>
                    AI-generated draft. A human surveyor must review and approve any claim decision.
                  </p>
                  <div className="review-required-banner" role="status">
                    <strong>Draft · surveyor review required</strong>
                    <span>This system does not approve or reject claims.</span>
                    {result.report.decision_reason && <p><strong>Draft rationale: </strong>{result.report.decision_reason}</p>}
                  </div>

                  <div style={{ marginBottom: 12 }}>
                    <h5 style={{ fontSize: 13, fontWeight: 600, marginBottom: 6, color: 'var(--text-secondary)' }}>Summary</h5>
                    <p style={{ margin: 0, fontSize: 13, lineHeight: 1.6 }}>{result.report.summary_text}</p>
                  </div>

                  {result.report.recommendations && result.report.recommendations.length > 0 && (
                    <div>
                      <h5 style={{ fontSize: 13, fontWeight: 600, marginBottom: 6, color: 'var(--text-secondary)' }}>💡 Recommendations</h5>
                      <ul style={{ margin: 0, paddingLeft: 20, fontSize: 12, lineHeight: 1.8 }}>
                        {result.report.recommendations.map((rec, i) => <li key={i}>{rec}</li>)}
                      </ul>
                    </div>
                  )}
                </ModuleCard>
              )}
            </div>
          </div>

          {/* ── Raw JSON ── */}
          <details className="card">
            <summary style={{ padding: 16, cursor: 'pointer', fontWeight: 600, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span>📄 Raw JSON Response</span>
              <button className="btn btn-secondary" onClick={(e) => { e.preventDefault(); handleCopy() }}
                style={{ padding: '4px 8px', fontSize: 12 }}>
                {copied ? '✅ Copied!' : '📋 Copy'}
              </button>
            </summary>
            <div className="json-viewer" style={{ maxHeight: 400, overflow: 'auto', padding: 16, fontSize: 11 }}>
              {JSON.stringify(result, null, 2)}
            </div>
          </details>
        </>
      )}
    </div>
  )
}
