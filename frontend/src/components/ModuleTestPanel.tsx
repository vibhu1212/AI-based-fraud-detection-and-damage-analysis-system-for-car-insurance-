import { useState, useRef, useCallback, useEffect } from 'react'

interface ModuleInfo {
  id: string
  name: string
  icon: string
  description: string
  buildType: string
  track: string
}

interface Props {
  module: ModuleInfo
}

const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000/api`

// ── Formatters ──────────────────────────────────────────────────────
const inr = (n: number) => `₹${n.toLocaleString('en-IN')}`
const pct = (n: number) => `${n.toFixed(1)}%`

// ── M1 Fraud Renderer ──────────────────────────────────────────────
function M1FraudRenderer({ out, preview }: { out: Record<string, unknown>; preview?: string }) {
  const elaB64 = out.ela_image_b64 as string | null
  const fraudScore = Number(out.fraud_score ?? 0)
  const fraudType = out.fraud_type as string ?? 'none'
  const method = out.method as string ?? 'heuristic'
  const exifValid = Boolean(out.exif_valid ?? true)
  const anomalies = (out.exif_anomalies ?? []) as string[]
  const warnings = (out.exif_warnings ?? []) as string[]
  const metadata = (out.metadata ?? {}) as Record<string, string>
  const evidenceQuality = out.evidence_quality as string ?? 'standard'
  const decisionPolicy = out.decision_policy as string ?? 'heuristic_default_with_metadata_guardrails'
  const factors = (out.decision_factors ?? {}) as Record<string, number | null>
  const modelRuntime = (out.model_runtime ?? {}) as Record<string, unknown>

  const scoreColor = fraudScore < 0.4 ? 'var(--accent-green)' : fraudScore < 0.7 ? 'var(--accent-orange)' : 'var(--accent-red)'
  const modelAvailable = Boolean(modelRuntime.model_available)
  const modelLoaded = Boolean(modelRuntime.model_loaded)
  const runtimeMode = modelRuntime.runtime_mode as string | undefined
  const promotionStatus = modelRuntime.promotion_status as string | undefined
  const generalizationRisk = modelRuntime.generalization_risk as string | undefined
  const sourceRun = modelRuntime.source_run as string | undefined
  const heuristicScore = Number(factors.heuristic_score ?? 0)
  const modelScore = factors.model_score == null ? null : Number(factors.model_score)
  const metadataRisk = Number(factors.metadata_risk ?? 0)

  return (
    <div className="m1-renderer">
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        <span className="status-badge ready"><span className="status-dot" /> Fraud Analysis Complete</span>
        <span style={{ fontSize: 11, background: 'rgba(124,58,237,0.12)', color: 'var(--accent-purple-light)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
          {method}
        </span>
        {modelLoaded && (
          <span style={{ fontSize: 11, background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            Model Assist Enabled
          </span>
        )}
        {!modelLoaded && modelAvailable && (
          <span style={{ fontSize: 11, background: 'rgba(245,158,11,0.12)', color: 'var(--accent-orange)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            Promoted Model Installed, Heuristic Active
          </span>
        )}
        {!exifValid && (
          <span style={{ fontSize: 11, background: 'rgba(239,68,68,0.12)', color: 'var(--accent-red)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            EXIF Anomalies Detected
          </span>
        )}
        {evidenceQuality === 'limited' && exifValid && (
          <span style={{ fontSize: 11, background: 'rgba(245,158,11,0.12)', color: 'var(--accent-orange)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            Metadata Limited
          </span>
        )}
        {generalizationRisk && (
          <span style={{ fontSize: 11, background: generalizationRisk === 'high' ? 'rgba(239,68,68,0.12)' : 'rgba(59,130,246,0.12)', color: generalizationRisk === 'high' ? 'var(--accent-red)' : 'var(--accent-cyan)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            Generalization Risk: {generalizationRisk}
          </span>
        )}
      </div>

      <div style={{ padding: '20px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 40, alignItems: 'center' }}>
        <div style={{ textAlign: 'center', position: 'relative', width: 120, height: 120 }}>
          <svg viewBox="0 0 100 100" style={{ transform: 'rotate(-90deg)', width: '100%', height: '100%' }}>
            <circle cx="50" cy="50" r="45" fill="none" stroke="var(--border)" strokeWidth="8" />
            <circle cx="50" cy="50" r="45" fill="none" stroke={scoreColor} strokeWidth="8" strokeDasharray="282.7" strokeDashoffset={282.7 - (282.7 * fraudScore)} style={{ transition: 'stroke-dashoffset 1s ease-out' }} />
          </svg>
          <div style={{ position: 'absolute', top: 0, left: 0, right: 0, bottom: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
            <span style={{ fontSize: 24, fontWeight: 800, color: scoreColor }}>{(fraudScore * 100).toFixed(0)}%</span>
            <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>Fraud Score</span>
          </div>
        </div>

        <div style={{ flex: 1 }}>
          <h4 style={{ margin: '0 0 8px 0', fontSize: 18, color: scoreColor }}>{fraudType.replace(/_/g, ' ').toUpperCase()}</h4>
          <p style={{ margin: 0, fontSize: 14, color: 'var(--text-secondary)', lineHeight: 1.5 }}>
            {fraudScore > 0.7
              ? 'High probability of digital manipulation detected. Artifact patterns or metadata traces suggest tampering.'
              : fraudScore > 0.4
                ? 'Suspicious forensic indicators detected. Manual review recommended.'
                : 'No strong signs of digital manipulation. Missing metadata alone is treated as weak evidence.'}
          </p>
          <div style={{ marginTop: 12, fontSize: 12, color: 'var(--text-muted)' }}>
            Decision policy: <strong>{decisionPolicy.replace(/_/g, ' ')}</strong>
            {runtimeMode && <> · Runtime mode: <strong>{runtimeMode.replace(/_/g, ' ')}</strong></>}
            {promotionStatus && <> · Promotion: <strong>{promotionStatus}</strong></>}
            {sourceRun && <> · Source run: <strong>{sourceRun}</strong></>}
          </div>
        </div>
      </div>

      <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 12 }}>
          <div style={{ padding: '12px 14px', background: 'var(--surface-sunken)', borderRadius: 8 }}>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 4 }}>Heuristic Score</div>
            <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{(heuristicScore * 100).toFixed(0)}%</div>
          </div>
          <div style={{ padding: '12px 14px', background: 'var(--surface-sunken)', borderRadius: 8 }}>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 4 }}>Model Score</div>
            <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{modelScore == null ? 'N/A' : `${(modelScore * 100).toFixed(0)}%`}</div>
          </div>
          <div style={{ padding: '12px 14px', background: 'var(--surface-sunken)', borderRadius: 8 }}>
            <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 4 }}>Metadata Risk</div>
            <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{(metadataRisk * 100).toFixed(0)}%</div>
          </div>
        </div>
        {generalizationRisk === 'high' && (
          <div style={{ marginTop: 12, padding: '12px 16px', background: 'rgba(245,158,11,0.1)', borderLeft: '4px solid var(--accent-orange)', borderRadius: '0 8px 8px 0', fontSize: 13, color: 'var(--text-secondary)' }}>
            The promoted fraud model is now enabled in assist mode. Cross-dataset validation is still weak, so treat the model contribution as advisory and verify suspicious cases manually.
          </div>
        )}
      </div>

      {(elaB64 || preview) && (
        <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
          <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
            Error Level Analysis (ELA)
          </h4>
          <p style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 16 }}>
            Differing JPEG compression levels are highlighted. Spliced or edited areas often show inconsistent recompression patterns.
          </p>
          <div className="depth-comparison">
            {preview && (
              <div className="depth-comparison-item">
                <div className="depth-comparison-label">Original Image</div>
                <img src={preview} alt="Original" className="depth-comparison-img" />
              </div>
            )}
            {elaB64 && (
              <div className="depth-comparison-item">
                <div className="depth-comparison-label">ELA Map</div>
                <img src={`data:image/jpeg;base64,${elaB64}`} alt="ELA Map" className="depth-comparison-img" style={{ border: '2px solid var(--border)' }} />
              </div>
            )}
          </div>
        </div>
      )}

      <div style={{ padding: '20px' }}>
        <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 16 }}>EXIF Forensics</h4>
        {anomalies.length > 0 && (
          <div style={{ marginBottom: 16, padding: '12px 16px', background: 'rgba(239,68,68,0.1)', borderLeft: '4px solid var(--accent-red)', borderRadius: '0 8px 8px 0' }}>
            <h5 style={{ margin: '0 0 8px 0', color: 'var(--accent-red)', fontSize: 13 }}>Anomalies Found:</h5>
            <ul style={{ margin: 0, paddingLeft: 20, color: 'var(--text-secondary)', fontSize: 13 }}>
              {anomalies.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          </div>
        )}
        {warnings.length > 0 && (
          <div style={{ marginBottom: 16, padding: '12px 16px', background: 'rgba(245,158,11,0.1)', borderLeft: '4px solid var(--accent-orange)', borderRadius: '0 8px 8px 0' }}>
            <h5 style={{ margin: '0 0 8px 0', color: 'var(--accent-orange)', fontSize: 13 }}>Context / Limitations:</h5>
            <ul style={{ margin: 0, paddingLeft: 20, color: 'var(--text-secondary)', fontSize: 13 }}>
              {warnings.map((a, i) => <li key={i}>{a}</li>)}
            </ul>
          </div>
        )}

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(200px, 1fr))', gap: 12 }}>
          {Object.entries(metadata).map(([k, v]) => (
            <div key={k} style={{ padding: '8px 12px', background: 'var(--surface-sunken)', borderRadius: 6 }}>
              <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: 4 }}>{k}</div>
              <div style={{ fontSize: 13, color: 'var(--text-primary)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>{v}</div>
            </div>
          ))}
          {Object.keys(metadata).length === 0 && (
            <div style={{ color: 'var(--text-muted)', fontSize: 13 }}>No standard EXIF tags found.</div>
          )}
        </div>
      </div>
    </div>
  )
}

// ── M5 Depth Renderer ──────────────────────────────────────────────
function M5DepthRenderer({ out, preview }: { out: Record<string, unknown>; preview?: string }) {
  const depthB64   = out.depth_map_b64 as string | null
  const overlayB64 = out.depth_overlay_b64 as string | null
  const overlay30B64 = out.depth_overlay_30_b64 as string | null
  const sideBySideB64 = out.sidebyside_b64 as string | null
  const contoursB64 = out.depth_contours_b64 as string | null
  const depth3DB64 = out.depth_3d_highlight_b64 as string | null
  const heatmapB64 = out.depth_heatmap_annotated_b64 as string | null
  const perDamage  = (out.per_damage ?? []) as Array<Record<string, unknown>>
  const damages    = (out.damages ?? []) as Array<Record<string, unknown>>

  const maxDepth    = out.max_deformation_depth_mm as number ?? 0
  const totalVol    = out.total_volume_cm3 as number ?? 0
  const measured    = out.num_damages_measured as number ?? 0
  const inferenceMs = out.inference_time_ms as number ?? 0
  const method      = out.method as string ?? 'N/A'
  const active      = (out.active_methods ?? []) as string[]

  return (
    <div className="m5-renderer">
      {/* Method badge */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        <span className="status-badge ready"><span className="status-dot" /> Depth Estimation Complete</span>
        <span style={{ fontSize: 11, background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
          {method.replace(/_/g, ' ')}
        </span>
        {active.map(m => (
          <span key={m} style={{ fontSize: 10, background: 'rgba(124,58,237,0.1)', color: 'var(--accent-purple-light)', padding: '2px 8px', borderRadius: 8, fontWeight: 600 }}>
            {m.replace(/_/g, ' ')}
          </span>
        ))}
      </div>

      {/* Stats grid */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)' }}>
        <div className="depth-stats-grid">
          <div className="depth-stat-card depth-stat-depth">
            <div className="depth-stat-value">{maxDepth.toFixed(2)}</div>
            <div className="depth-stat-unit">mm</div>
            <div className="depth-stat-label">Max Deformation</div>
          </div>
          <div className="depth-stat-card depth-stat-volume">
            <div className="depth-stat-value">{totalVol.toFixed(2)}</div>
            <div className="depth-stat-unit">cm³</div>
            <div className="depth-stat-label">Total Volume</div>
          </div>
          <div className="depth-stat-card depth-stat-count">
            <div className="depth-stat-value">{measured}</div>
            <div className="depth-stat-unit">regions</div>
            <div className="depth-stat-label">Damages Measured</div>
          </div>
          <div className="depth-stat-card depth-stat-time">
            <div className="depth-stat-value">{(inferenceMs / 1000).toFixed(1)}</div>
            <div className="depth-stat-unit">sec</div>
            <div className="depth-stat-label">Inference Time</div>
          </div>
        </div>
      </div>

      {/* Enhanced Visual Comparison Grid */}
      {(depthB64 || overlayB64 || sideBySideB64) && (
        <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
          <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 16, display: 'flex', alignItems: 'center', gap: 8 }}>
            🎨 Depth Map Visualizations
          </h4>
          
          {/* Primary Comparison: Original vs Depth Map */}
          <div className="depth-comparison" style={{ marginBottom: 20 }}>
            {preview && (
              <div className="depth-comparison-item">
                <div className="depth-comparison-label">Original Image</div>
                <img src={preview} alt="Original" className="depth-comparison-img" />
              </div>
            )}
            {depthB64 && (
              <div className="depth-comparison-item">
                <div className="depth-comparison-label">
                  <span style={{ display: 'inline-block', width: 10, height: 10, borderRadius: 2, background: 'linear-gradient(135deg, #000004, #bc3754, #fcffa4)', marginRight: 6 }} />
                  Depth Map (Inferno)
                </div>
                <img src={`data:image/jpeg;base64,${depthB64}`} alt="Depth Map" className="depth-comparison-img" style={{ border: '2px solid var(--accent-cyan)' }} />
              </div>
            )}
          </div>

          {/* Overlay Variations */}
          {(overlayB64 || overlay30B64) && (
            <div style={{ marginBottom: 20 }}>
              <h4 style={{ fontSize: 13, fontWeight: 600, marginBottom: 12, color: 'var(--text-secondary)' }}>
                🔬 Depth Overlay Blends
              </h4>
              <div className="depth-comparison">
                {overlayB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">50% Blend</div>
                    <img src={`data:image/jpeg;base64,${overlayB64}`} alt="50% Overlay" className="depth-comparison-img" style={{ border: '2px solid var(--accent-purple)' }} />
                  </div>
                )}
                {overlay30B64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">30% Blend (Subtle)</div>
                    <img src={`data:image/jpeg;base64,${overlay30B64}`} alt="30% Overlay" className="depth-comparison-img" style={{ border: '2px solid var(--accent-green)' }} />
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Advanced Visualizations */}
          {(contoursB64 || depth3DB64 || heatmapB64) && (
            <div style={{ marginBottom: 20 }}>
              <h4 style={{ fontSize: 13, fontWeight: 600, marginBottom: 12, color: 'var(--text-secondary)' }}>
                🌊 Advanced Depth Analysis
              </h4>
              <div className="depth-comparison">
                {contoursB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">Depth Contours</div>
                    <img src={`data:image/jpeg;base64,${contoursB64}`} alt="Contours" className="depth-comparison-img" style={{ border: '2px solid var(--accent-orange)' }} />
                  </div>
                )}
                {depth3DB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">3D Depth Highlight</div>
                    <img src={`data:image/jpeg;base64,${depth3DB64}`} alt="3D Highlight" className="depth-comparison-img" style={{ border: '2px solid var(--accent-purple-light)' }} />
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Annotated Heatmap (Full Width) */}
          {heatmapB64 && (
            <div style={{ marginTop: 16 }}>
              <div className="depth-comparison-label" style={{ marginBottom: 8 }}>🔥 Depth Heatmap with Damage Annotations</div>
              <img
                src={`data:image/jpeg;base64,${heatmapB64}`}
                alt="Annotated Heatmap"
                style={{ width: '100%', maxHeight: 500, objectFit: 'contain', borderRadius: 12, border: '2px solid var(--accent-red)' }}
              />
            </div>
          )}

          {/* Side-by-Side (Full Width) */}
          {sideBySideB64 && (
            <div style={{ marginTop: 16 }}>
              <div className="depth-comparison-label" style={{ marginBottom: 8 }}>📊 Side-by-Side Comparison</div>
              <img
                src={`data:image/jpeg;base64,${sideBySideB64}`}
                alt="Side by Side"
                style={{ width: '100%', maxHeight: 400, objectFit: 'contain', borderRadius: 12, border: '2px solid var(--border)' }}
              />
            </div>
          )}
        </div>
      )}

      {/* Per-damage depth table */}
      {perDamage.length > 0 && (
        <div style={{ padding: '20px' }}>
          <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 16 }}>📊 Per-Damage Depth Analysis</h4>
          <div className="damage-depth-table-container">
            <table className="damage-depth-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Type</th>
                  <th>Part</th>
                  <th>Depth (mm)</th>
                  <th>Volume (cm³)</th>
                  <th>Area (mm²)</th>
                  <th>Depth Gauge</th>
                </tr>
              </thead>
              <tbody>
                {perDamage.map((pd, i) => {
                  const depthMm = Number(pd.deformation_depth_mm ?? pd.max_depth_mm ?? 0)
                  const vol = Number(pd.damage_volume_cm3 ?? 0)
                  const area = Number(pd.affected_area_mm2 ?? 0)
                  const gaugeWidth = Math.min(100, (depthMm / Math.max(maxDepth, 1)) * 100)
                  const gaugeColor = depthMm < 3 ? 'var(--accent-green)' : depthMm < 7 ? 'var(--accent-orange)' : 'var(--accent-red)'
                  return (
                    <tr key={i}>
                      <td style={{ fontWeight: 700, color: 'var(--accent-purple-light)' }}>{Number(pd.damage_index ?? i)}</td>
                      <td>{String(pd.damage_type ?? damages[i]?.damage_type ?? '—')}</td>
                      <td>{String(pd.part ?? damages[i]?.part ?? '—')}</td>
                      <td style={{ fontWeight: 700 }}>{depthMm.toFixed(2)}</td>
                      <td>{vol.toFixed(4)}</td>
                      <td>{area.toFixed(0)}</td>
                      <td style={{ minWidth: 120 }}>
                        <div className="depth-gauge-track">
                          <div className="depth-gauge-fill" style={{ width: `${gaugeWidth}%`, background: gaugeColor }} />
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}


// ── M6 Cost Renderer ───────────────────────────────────────────────
function M6CostRenderer({ out }: { out: Record<string, unknown> }) {
  const summary   = (out.summary ?? {}) as Record<string, unknown>
  const lineItems = (out.line_items ?? []) as Record<string, unknown>[]
  const vehicle   = (out.vehicle ?? {}) as Record<string, unknown>

  const grandTotal  = Number(summary.grand_total_with_gst ?? 0)
  const totalGst    = Number(summary.total_gst ?? 0)
  const totalDep    = Number(summary.total_depreciation ?? 0)
  const settlement  = Number(summary.total_settlement_estimate ?? 0)
  const depthAdj    = summary.depth_adjusted as boolean ?? false
  const severity    = out.overall_severity as string ?? 'N/A'
  const sevScore    = Number(out.severity_score ?? 0)
  const dmgCount    = Number(out.damages_detected ?? 0)

  return (
    <div className="m6-renderer">
      {/* Header badges */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        <span className="status-badge ready"><span className="status-dot" /> Cost Estimation Complete</span>
        {depthAdj && (
          <span style={{ fontSize: 11, background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
            🔬 Depth-Adjusted
          </span>
        )}
        <span style={{ fontSize: 11, background: 'rgba(245,158,11,0.12)', color: 'var(--accent-orange)', padding: '3px 10px', borderRadius: 12, fontWeight: 600 }}>
          Severity: {String(severity)} ({sevScore.toFixed(3)})
        </span>
        <span style={{ fontSize: 11, color: 'var(--text-muted)' }}>
          {String(vehicle.brand)} {String(vehicle.model)} · {String(vehicle.segment)} · {String(vehicle.age_years)}yr
        </span>
      </div>

      {/* Cost summary cards */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)' }}>
        <div className="cost-summary-grid">
          <div className="cost-card cost-card-total">
            <div className="cost-card-label">Grand Total (incl. GST)</div>
            <div className="cost-card-value">{inr(grandTotal)}</div>
          </div>
          <div className="cost-card cost-card-settlement">
            <div className="cost-card-label">Claim Settlement Estimate</div>
            <div className="cost-card-value">{inr(settlement)}</div>
          </div>
          <div className="cost-card cost-card-gst">
            <div className="cost-card-label">Total GST</div>
            <div className="cost-card-value">{inr(totalGst)}</div>
          </div>
          <div className="cost-card cost-card-dep">
            <div className="cost-card-label">Depreciation Deducted</div>
            <div className="cost-card-value">{inr(totalDep)}</div>
          </div>
        </div>
      </div>

      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)' }}>
        <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 4 }}>
          💰 Cost Breakdown — {String(dmgCount)} damage{dmgCount !== 1 ? 's' : ''} detected
        </h4>
        <p style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 16 }}>
          Each row shows the cost estimate for an individual damage. Depth-adjusted items are marked with a multiplier badge.
        </p>
      </div>

      {lineItems.length > 0 && (
        <div style={{ padding: '0 20px 20px' }}>
          <div className="cost-breakdown-table-container">
            <table className="cost-breakdown-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Part</th>
                  <th>Damage</th>
                  <th>Severity</th>
                  <th>Repair</th>
                  <th>Replace</th>
                  <th>Paint</th>
                  <th>Labor</th>
                  <th>GST</th>
                  <th>Depth</th>
                  <th>Settlement</th>
                  <th>Breakdown</th>
                </tr>
              </thead>
              <tbody>
                {lineItems.map((li, i) => {
                  const repair  = Number(li.base_repair ?? 0)
                  const replace = Number(li.base_replace ?? 0)
                  const paint   = Number(li.base_paint ?? 0)
                  const labor   = Number(li.labor ?? 0)
                  const total   = repair + replace + paint + labor
                  const costSettlement = Number(li.settlement ?? 0)
                  const dMult   = Number(li.depth_multiplier ?? 1)
                  const dMm     = Number(li.depth_mm ?? 0)
                  const sev     = String(li.severity ?? 'moderate')
                  const sevClass = sev === 'severe' ? 'sev-severe' : sev === 'minor' ? 'sev-minor' : 'sev-moderate'

                  const repairPct  = total > 0 ? (repair / total * 100) : 0
                  const replacePct = total > 0 ? (replace / total * 100) : 0
                  const paintPct   = total > 0 ? (paint / total * 100) : 0
                  const laborPct   = total > 0 ? (labor / total * 100) : 0

                  return (
                    <tr key={i}>
                      <td style={{ fontWeight: 700, color: 'var(--accent-purple-light)' }}>{Number(li.damage_index ?? i)}</td>
                      <td>{String(li.part ?? '—').replace(/_/g, ' ')}</td>
                      <td>{String(li.damage_type ?? '—')}</td>
                      <td><span className={`sev-badge ${sevClass}`}>{sev}</span></td>
                      <td>{inr(repair)}</td>
                      <td>{inr(replace)}</td>
                      <td>{inr(paint)}</td>
                      <td>{inr(labor)}</td>
                      <td style={{ color: 'var(--text-muted)' }}>{inr(Number(li.gst ?? 0))}</td>
                      <td>
                        {dMult > 1 ? (
                          <span className="depth-mult-badge">×{dMult.toFixed(2)} ({dMm.toFixed(1)}mm)</span>
                        ) : (
                          <span style={{ color: 'var(--text-muted)', fontSize: 11 }}>—</span>
                        )}
                      </td>
                      <td style={{ fontWeight: 800, fontSize: 14 }}>{inr(costSettlement)}</td>
                      <td style={{ minWidth: 130 }}>
                        <div className="cost-bar-track">
                          <div className="cost-bar-seg cost-bar-repair" style={{ width: `${repairPct}%` }} title={`Repair: ${pct(repairPct)}`} />
                          <div className="cost-bar-seg cost-bar-replace" style={{ width: `${replacePct}%` }} title={`Replace: ${pct(replacePct)}`} />
                          <div className="cost-bar-seg cost-bar-paint" style={{ width: `${paintPct}%` }} title={`Paint: ${pct(paintPct)}`} />
                          <div className="cost-bar-seg cost-bar-labor" style={{ width: `${laborPct}%` }} title={`Labor: ${pct(laborPct)}`} />
                        </div>
                      </td>
                    </tr>
                  )
                })}
              </tbody>
              <tfoot>
                <tr>
                  <td colSpan={10} style={{ textAlign: 'right', fontWeight: 700, fontSize: 13 }}>TOTAL SETTLEMENT →</td>
                  <td style={{ fontWeight: 900, fontSize: 16, background: 'rgba(16,185,129,0.1)', color: 'var(--accent-green)' }}>{inr(settlement)}</td>
                  <td>
                    <div style={{ display: 'flex', gap: 4, fontSize: 9, flexWrap: 'wrap' }}>
                      <span style={{ color: '#ef4444' }}>■ Repair</span>
                      <span style={{ color: '#f59e0b' }}>■ Replace</span>
                      <span style={{ color: '#3b82f6' }}>■ Paint</span>
                      <span style={{ color: '#8b5cf6' }}>■ Labor</span>
                    </div>
                  </td>
                </tr>
              </tfoot>
            </table>
          </div>
        </div>
      )}

      {Boolean(out.overlay_image_b64) && typeof out.overlay_image_b64 === 'string' && (
        <div style={{ padding: '0 20px 20px', borderTop: '1px solid var(--border)' }}>
          <div style={{ fontSize: 13, fontWeight: 700, margin: '16px 0 12px', color: 'var(--text-secondary)' }}>
            🔍 Annotated Damages Preview
          </div>
          <img 
            src={`data:image/jpeg;base64,${out.overlay_image_b64}`} 
            style={{ width: '100%', maxHeight: '450px', objectFit: 'contain', borderRadius: 'var(--radius)', border: '1px solid var(--border)', background: 'var(--bg-primary)' }} 
            alt="Damage Overlay" 
          />
        </div>
      )}
    </div>
  )
}


// ── Main Component ──────────────────────────────────────────────────
export default function ModuleTestPanel({ module }: Props) {
  const handleKeyDown = (e: React.KeyboardEvent, action: () => void) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      action()
    }
  }

  const [images, setImages] = useState<File[]>([])
  const [previews, setPreviews] = useState<string[]>([])
  const [isProcessing, setIsProcessing] = useState(false)
  const [results, setResults] = useState<object[]>([])
  const [error, setError] = useState<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const [copiedIndex, setCopiedIndex] = useState<number | null>(null)
  const [online, setOnline] = useState<boolean | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)

  // Check backend connectivity
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then(r => setOnline(r.ok))
      .catch(() => setOnline(false))
  }, [])

  const handleFiles = useCallback((files: FileList) => {
    const newFiles = Array.from(files).filter(f => f.type.startsWith('image/'))
    setImages(prev => [...prev, ...newFiles])
    
    Promise.all(newFiles.map(file => {
      return new Promise<string>((resolve) => {
        const reader = new FileReader()
        reader.onload = (e) => resolve(e.target?.result as string)
        reader.readAsDataURL(file)
      })
    })).then(newPreviews => {
      setPreviews(prev => [...prev, ...newPreviews])
    })
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    handleFiles(e.dataTransfer.files)
  }, [handleFiles])

  const processModule = useCallback(async () => {
    if (images.length === 0) return
    setIsProcessing(true)
    setResults([])
    setError(null)

    const formData = new FormData()
    images.forEach(img => formData.append('files', img))

    try {
      const res = await fetch(`${API_BASE}/modules/${module.id}/process`, {
        method: 'POST',
        body: formData,
      })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || `HTTP ${res.status}`)
      setResults(Array.isArray(json) ? json : [json])
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Request failed')
    } finally {
      setIsProcessing(false)
    }
  }, [images, module.id])

  const clearAll = useCallback(() => {
    setImages([])
    setPreviews([])
    setResults([])
    setError(null)
  }, [])

  const handleCopy = useCallback((idx: number, data: string) => {
    navigator.clipboard.writeText(data)
    setCopiedIndex(idx)
    setTimeout(() => setCopiedIndex(null), 2000)
  }, [])

  return (
    <div className="module-test-panel">
      <div className="page-header">
        <h2>{module.icon} {module.id}: {module.name}</h2>
        <p>
          {module.description} · Build: {module.buildType} · Track: {module.track}
          &nbsp;&nbsp;
          {online === null ? '⏳ Checking backend...' : online ? '🟢 Backend Live' : '🔴 Backend Offline'}
        </p>
      </div>

      {/* Upload Zone */}
      <div className="card">
        <div className="card-header">
          <h3>📤 Input Images</h3>
          {images.length > 0 && (
            <button
              className="btn btn-danger"
              onClick={(e) => {
                if (isProcessing) {
                  e.preventDefault()
                  return
                }
                clearAll()
              }}
              aria-disabled={isProcessing}
              title={isProcessing ? "Cannot clear images while processing" : "Clear all uploaded images"}
            >
              Clear All
            </button>
          )}
        </div>
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload images drop zone"
          className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => fileInput.current?.click()}
          onKeyDown={(e) => handleKeyDown(e, () => fileInput.current?.click())}
        >
          <div className="upload-icon">📷</div>
          <h4>Drop images here or click to upload</h4>
          <p>Supports JPEG, PNG · Upload vehicle damage photos for analysis</p>
          <input
            ref={fileInput}
            type="file"
            accept="image/*"
            multiple
            style={{ display: 'none' }}
            onChange={(e) => e.target.files && handleFiles(e.target.files)}
          />
        </div>

        {previews.length > 0 && (
          <div className="image-preview-grid">
            {previews.map((src, i) => (
              <div key={i} style={{ position: 'relative', display: 'inline-block' }}>
                <img src={src} alt={`Upload ${i + 1}`} />
                <button
                  aria-label="Remove image"
                  onClick={(e) => {
                    e.stopPropagation()
                    if (isProcessing) {
                      e.preventDefault()
                      return
                    }
                    setImages(prev => prev.filter((_, idx) => idx !== i))
                    setPreviews(prev => prev.filter((_, idx) => idx !== i))
                    setResults(prev => prev.filter((_, idx) => idx !== i))
                  }}
                  aria-disabled={isProcessing}
                  style={{
                    position: 'absolute', top: 4, right: 4,
                    background: 'rgba(0,0,0,0.65)', color: '#fff',
                    border: 'none', borderRadius: '50%',
                    width: 22, height: 22, cursor: isProcessing ? 'not-allowed' : 'pointer',
                    fontSize: 13, lineHeight: '22px', textAlign: 'center', padding: 0,
                    opacity: isProcessing ? 0.5 : 1,
                  }}
                  title={isProcessing ? "Cannot remove image while processing" : "Remove image"}
                >✕</button>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Process Button */}
      <div style={{ display: 'flex', gap: 12, alignItems: 'center' }}>
        <button
          className="btn btn-primary"
          onClick={(e) => {
            if (images.length === 0 || isProcessing) {
              e.preventDefault();
              return;
            }
            processModule();
          }}
          aria-disabled={images.length === 0 || isProcessing}
          aria-busy={isProcessing}
          title={images.length === 0 ? "Upload an image first to run the module" : isProcessing ? "Module is currently processing" : `Run ${module.id}`}
        >
          {isProcessing ? (
            <><span className="loading-spinner" />Processing...</>
          ) : (
            <>▶ Run {module.id}</>
          )}
        </button>
        <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
          {images.length} image{images.length !== 1 ? 's' : ''} selected
        </span>
      </div>

      {/* Error */}
      {error && (
        <div className="results-panel" style={{ borderColor: '#ef4444' }}>
          <div className="results-header">
            <h4>❌ Error</h4>
          </div>
          <div className="results-body">
            <div className="json-viewer" style={{ color: '#ef4444' }}>{error}</div>
          </div>
        </div>
      )}

      {/* Results — one card per image */}
      {results.map((result, idx) => {
        const r = result as Record<string, unknown>
        const out = r.output as Record<string, unknown> | undefined
        const cleanResult = out
          ? { ...r, output: Object.fromEntries(Object.entries(out).filter(([k]) => !k.endsWith('_b64'))) }
          : r

        // Choose the correct renderer
        const isM5 = module.id === 'M5'
        const isM6 = module.id === 'M6'

        return (
          <div key={idx} className="results-panel">
            <div className="results-header">
              <h4>
                <span className="status-badge ready"><span className="status-dot" /> Success</span>
                {module.id} · {String(r.filename)} ({String(r.processing_time_ms)}ms)
              </h4>
              <button
                className="btn btn-secondary"
                onClick={() => handleCopy(idx, JSON.stringify(cleanResult, null, 2))}
                aria-live="polite"
              >
                {copiedIndex === idx ? '✅ Copied!' : '📋 Copy JSON'}
              </button>
            </div>

            {/* ── M1 Custom Renderer ── */}
            {module.id === 'M1' && out && <M1FraudRenderer out={out} preview={previews[idx]} />}

            {/* ── M5 Custom Renderer ── */}
            {isM5 && out && <M5DepthRenderer out={out} preview={previews[idx]} />}

            {/* ── M6 Custom Renderer ── */}
            {isM6 && out && <M6CostRenderer out={out} />}

            {/* ── PII comparison (M0 only) ── */}
            {module.id !== 'M1' && module.id !== 'M5' && module.id !== 'M6' && !!out?.redacted_image_b64 && (
              <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 14, fontWeight: 600 }}>🔒 PII Masking Result</span>
                  {out.pii_found
                    ? <span style={{ background: '#fef3c7', color: '#92400e', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                        ⚠️ {String(out.faces_detected)} face(s) · {String(out.plates_detected)} plate(s) masked
                      </span>
                    : <span style={{ background: '#d1fae5', color: '#065f46', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                        ✅ No PII detected
                      </span>
                  }
                  {Boolean(out.ocr_validated) && (
                    <span style={{ background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                      🔬 OCR Validated
                    </span>
                  )}
                </div>
                <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(124,58,237,0.05)', borderRadius: 8, fontSize: 12, color: 'var(--text-muted)' }}>
                  <strong style={{ color: 'var(--text-primary)' }}>Two-Stage Pipeline:</strong> YOLO11 detects potential regions → PaddleOCR validates license plates → Only validated detections are blurred
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Original</p>
                    {previews[idx] && <img src={previews[idx]} alt="Original" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />}
                  </div>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Redacted (Gaussian Blur 99×99)</p>
                    {typeof out?.redacted_image_b64 === 'string' && (
                      <img
                        src={`data:image/jpeg;base64,${out?.redacted_image_b64}`}
                        alt="Redacted"
                        style={{ width: '100%', borderRadius: 8, border: '2px solid #7c3aed' }}
                      />
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ── Part Segmentation Overlay (M3 only) ── */}
            {!isM5 && !isM6 && !!out?.overlay_image_b64 && module.id === 'M3' && (
              <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 14, fontWeight: 600 }}>🏷️ Part Segmentation Result</span>
                  <span style={{ background: 'rgba(124,58,237,0.12)', color: 'var(--accent-purple-light)', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                    {String(out.total_parts_detected)} parts detected
                  </span>
                  <span style={{ background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                    Model: {String(out.model_used)}
                  </span>
                </div>
                <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(124,58,237,0.05)', borderRadius: 8, fontSize: 12, color: 'var(--text-muted)' }}>
                  <strong style={{ color: 'var(--text-primary)' }}>YOLO11m Segmentation:</strong> Trained model detects and segments vehicle parts with bounding boxes and confidence scores
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Original</p>
                    {previews[idx] && <img src={previews[idx]} alt="Original" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />}
                  </div>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Part Segmentation Overlay</p>
                    {typeof out?.overlay_image_b64 === 'string' && (
                      <img
                        src={`data:image/jpeg;base64,${out?.overlay_image_b64}`}
                        alt="Part Segmentation"
                        style={{ width: '100%', borderRadius: 8, border: '2px solid #7c3aed' }}
                      />
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ── Damage Detection Overlay (M4 only) ── */}
            {!isM5 && !isM6 && !!out?.overlay_image_b64 && module.id === 'M4' && (
              <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
                  <span style={{ fontSize: 14, fontWeight: 600 }}>🔬 Damage Detection Result</span>
                  <span style={{ background: 'rgba(239,68,68,0.12)', color: '#dc2626', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                    {String(out.total_damages)} damage(s) detected
                  </span>
                  {Boolean(out.severity && typeof out.severity === 'object') && (
                    <span style={{ 
                      background: (out.severity as Record<string, unknown>).severity_level === 'severe' ? 'rgba(239,68,68,0.12)' : 
                                 (out.severity as Record<string, unknown>).severity_level === 'moderate' ? 'rgba(251,191,36,0.12)' : 
                                 'rgba(34,197,94,0.12)',
                      color: (out.severity as Record<string, unknown>).severity_level === 'severe' ? '#dc2626' : 
                            (out.severity as Record<string, unknown>).severity_level === 'moderate' ? '#f59e0b' : 
                            '#16a34a',
                      fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 
                    }}>
                      Severity: {String((out.severity as Record<string, unknown>).severity_level).toUpperCase()}
                    </span>
                  )}
                  <span style={{ background: 'rgba(6,182,212,0.12)', color: 'var(--accent-cyan)', fontSize: 11, padding: '2px 8px', borderRadius: 4, fontWeight: 600 }}>
                    Model: {String(out.model_used)}
                  </span>
                </div>
                <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(239,68,68,0.05)', borderRadius: 8, fontSize: 12, color: 'var(--text-muted)' }}>
                  <strong style={{ color: 'var(--text-primary)' }}>YOLO11m Enhanced:</strong> Production-grade damage detection with confidence filtering (40%+), size validation, and severity scoring
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Original</p>
                    {previews[idx] && <img src={previews[idx]} alt="Original" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />}
                  </div>
                  <div>
                    <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Damage Detection Overlay</p>
                    {typeof out?.overlay_image_b64 === 'string' && (
                      <img
                        src={`data:image/jpeg;base64,${out?.overlay_image_b64}`}
                        alt="Damage Detection"
                        style={{ width: '100%', borderRadius: 8, border: '2px solid #ef4444' }}
                      />
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* ── Generic metrics (for non-M1/M5/M6 modules) ── */}
            {module.id !== 'M1' && module.id !== 'M5' && module.id !== 'M6' && (
              <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)' }}>
                <div className="metrics-grid">
                  {Object.entries(out ?? r)
                    .filter(([, v]) => typeof v === 'number')
                    .slice(0, 4)
                    .map(([key, value]) => (
                      <div key={key} className="metric-card">
                        <div className="metric-value">
                          {typeof value === 'number' && value < 1 && value > 0
                            ? `${(value * 100).toFixed(1)}%`
                            : key.includes('time') || key.includes('ms') ? `${String(value)}ms` : String(value)}
                        </div>
                        <div className="metric-label">{key.replace(/_/g, ' ')}</div>
                      </div>
                    ))}
                </div>
              </div>
            )}

            {/* ── JSON viewer (all modules — collapsible for M5/M6) ── */}
            <details open={!isM5 && !isM6}>
              <summary style={{ padding: '12px 20px', fontSize: 12, fontWeight: 600, color: 'var(--text-muted)', cursor: 'pointer', borderTop: '1px solid var(--border)' }}>
                📄 Raw JSON Response
              </summary>
              <div className="results-body">
                <div className="json-viewer">{JSON.stringify(cleanResult, null, 2)}</div>
              </div>
            </details>
          </div>
        )
      })}
    </div>
  )
}
