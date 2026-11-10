/**
 * M5 — 3D Damage Depth Estimation renderer (API contract v4, plan §10).
 *
 * This file lives in `frontend/src` on purpose: the previous copy was imported
 * from `modules/m5_depth_estimation/frontend/`, i.e. the app bundled code out of
 * a tree that is itself only kept for reference.
 *
 * Two rules shape the markup:
 *
 *  1. A number never appears without its qualification. Every deformation
 *     figure is shown with its 95 % interval and its measurement grade, and a
 *     region the module declined to measure renders as an em dash — never as
 *     "0.00 mm", which is indistinguishable from a flat panel.
 *  2. The header states what actually produced the numbers. If the run
 *     degraded, that is on screen, not hidden in a log line.
 */

import type { CSSProperties } from 'react'

interface Props {
  out: Record<string, unknown>
  preview?: string
}

type Grade = string

const GRADE_CHIP: Record<Grade, { background: string; color: string; label: string }> = {
  MEASURABLE: {
    background: 'rgba(34,197,94,0.14)',
    color: 'var(--accent-green)',
    label: 'MEASURABLE',
  },
  SCREENING: {
    background: 'rgba(249,115,22,0.14)',
    color: 'var(--accent-orange)',
    label: 'SCREENING',
  },
  QUALITATIVE: {
    background: 'rgba(234,179,8,0.14)',
    color: '#eab308',
    label: 'QUALITATIVE',
  },
  UNAVAILABLE: {
    background: 'rgba(148,163,184,0.14)',
    color: 'var(--text-secondary)',
    label: 'UNAVAILABLE',
  },
}

function chipFor(grade?: string) {
  return GRADE_CHIP[grade ?? ''] ?? GRADE_CHIP.UNAVAILABLE
}

function asArray(value: unknown): Array<Record<string, unknown>> {
  return Array.isArray(value) ? (value as Array<Record<string, unknown>>) : []
}

function asStringArray(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((v): v is string => typeof v === 'string') : []
}

function asNum(value: unknown, fallback = 0): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

function asNullableNum(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** "12.4 mm" or an em dash when the module declined to publish a magnitude. */
function magnitude(value: unknown, unit: string, digits = 1): string {
  const v = asNullableNum(value)
  if (v === null) return '—'
  return `${v.toFixed(digits)} ${unit}`
}

function intervalLabel(interval: unknown): string {
  if (!Array.isArray(interval) || interval.length !== 2) return '—'
  const lo = asNullableNum(interval[0])
  const hi = asNullableNum(interval[1])
  if (lo === null || hi === null) return '—'
  return `${lo.toFixed(1)} – ${hi.toFixed(1)} mm`
}

function CrossSectionChart({ profile }: { profile?: unknown }) {
  if (!Array.isArray(profile) || profile.length < 2) return null

  const validProfile = profile.map(p => {
    const obj = (p && typeof p === 'object' ? p : {}) as Record<string, unknown>
    return {
      dent_depth_mm: asNum(obj.dent_depth_mm),
      pos_pct: asNum(obj.pos_pct),
    }
  })

  const maxDent = Math.max(...validProfile.map(p => p.dent_depth_mm), 0.1)
  const width = 240
  const height = 45
  const padding = 10

  const points = validProfile.map((p, i) => {
    const x = padding + (i / (validProfile.length - 1)) * (width - 2 * padding)
    const norm = p.dent_depth_mm / (maxDent * 1.2 || 1.0)
    const y = padding + norm * (height - 2 * padding)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })

  const pathD = `M ${points.join(' L ')}`
  const fillD = `M ${padding},${padding} L ${points.join(' L ')} L ${width - padding},${padding} Z`

  return (
    <div style={{ marginTop: 6, padding: '6px 8px', borderRadius: 6, background: 'rgba(15,23,42,0.6)', border: '1px solid rgba(255,255,255,0.08)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 9, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 2 }}>
        <span>📐 Dent Profile</span>
        <span style={{ color: 'var(--accent-cyan)' }}>{maxDent.toFixed(1)} mm</span>
      </div>
      <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`} style={{ overflow: 'visible' }}>
        <line x1={padding} y1={padding} x2={width - padding} y2={padding} stroke="#38bdf8" strokeDasharray="3 3" strokeWidth="1.2" />
        <path d={fillD} fill="rgba(239, 68, 68, 0.25)" />
        <path d={pathD} fill="none" stroke="#ef4444" strokeWidth="1.8" strokeLinecap="round" />
        <circle cx={padding} cy={padding} r="2" fill="#38bdf8" />
        <circle cx={width - padding} cy={padding} r="2" fill="#38bdf8" />
      </svg>
    </div>
  )
}

export default function M5DepthRenderer({ out, preview }: Props) {
  const status = (out.status as string) ?? 'success'
  const degraded = status !== 'success'

  const method = (out.method as string) ?? 'none'
  const depthSource = (out.depth_source as string) ?? 'unavailable'
  const grade = (out.measurement_grade as string) ?? 'UNAVAILABLE'
  const chip = chipFor(grade)

  const active = asStringArray(out.active_methods)
  const warnings = asStringArray(out.measurement_warnings).filter(Boolean)

  const maxDepth = asNullableNum(out.max_deformation_depth_mm)
  const totalVol = asNullableNum(out.total_volume_cm3)
  const measured = asNum(out.num_damages_measured)
  const analyzed = asNum(out.num_damages_analyzed, asArray(out.per_damage).length)
  const inferenceMs = asNum(out.inference_time_ms)
  const peakInterval = out.max_deformation_interval_mm

  const scaleSource = out.scale_source as string | undefined
  const focalPx = asNullableNum(out.focal_length_px)
  const sPx = asNullableNum(out.scale_factor_m_per_px)

  const perDamage = asArray(out.per_damage)
  const damages = asArray(out.damages)

  const depthB64 = out.depth_map_b64 as string | undefined
  const overlayB64 = out.depth_overlay_b64 as string | undefined
  const overlay30B64 = out.depth_overlay_30_b64 as string | undefined
  const sideBySideB64 = out.sidebyside_b64 as string | undefined
  const contoursB64 = out.depth_contours_b64 as string | undefined
  const depth3DB64 = out.depth_3d_highlight_b64 as string | undefined
  const heatmapB64 = out.depth_heatmap_annotated_b64 as string | undefined

  // The honest headline: nothing measured means "no magnitude", not zero.
  const nothingMeasured = measured === 0
  const headlineValue = nothingMeasured ? '—' : (maxDepth ?? 0).toFixed(2)
  const headlineLabel = nothingMeasured
    ? 'Not Measurable'
    : 'Max Deformation'
  const headlineUnit = nothingMeasured ? '' : 'mm'

  const chipStyle = (g: string): CSSProperties => {
    const c = chipFor(g)
    return {
      fontSize: 10,
      background: c.background,
      color: c.color,
      padding: '2px 8px',
      borderRadius: 8,
      fontWeight: 700,
      letterSpacing: 0.4,
    }
  }

  return (
    <div className="m5-renderer">
      {/* ── Header: what actually happened ─────────────────────────────── */}
      <div
        style={{
          padding: '14px 20px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          gap: 8,
          alignItems: 'center',
          flexWrap: 'wrap',
        }}
      >
        <span
          className={`status-badge ${degraded ? '' : 'ready'}`}
          style={degraded ? { color: 'var(--accent-orange)' } : undefined}
        >
          <span className="status-dot" />
          {degraded ? 'Degraded — ' : 'Depth Estimation Complete'}
        </span>

        <span
          style={{
            fontSize: 11,
            background: 'rgba(6,182,212,0.12)',
            color: 'var(--accent-cyan)',
            padding: '3px 10px',
            borderRadius: 12,
            fontWeight: 600,
          }}
        >
          {method.replace(/_/g, ' ')}
        </span>

        <span style={chipStyle(grade)} title="Measurement grade (plan §8.3)">
          {chip.label}
        </span>

        <span
          style={{
            fontSize: 10,
            background: 'rgba(148,163,184,0.12)',
            color: 'var(--text-secondary)',
            padding: '2px 8px',
            borderRadius: 8,
            fontWeight: 600,
          }}
          title="Depth source — magnitudes are only published for a metric model"
        >
          depth: {depthSource}
        </span>

        {active.map((m) => (
          <span
            key={m}
            style={{
              fontSize: 10,
              background: 'rgba(124,58,237,0.1)',
              color: 'var(--accent-purple-light)',
              padding: '2px 8px',
              borderRadius: 8,
              fontWeight: 600,
            }}
          >
            {m.replace(/_/g, ' ')}
          </span>
        ))}
      </div>

      {/* ── Degraded banner ────────────────────────────────────────────── */}
      {degraded && (
        <div
          style={{
            margin: '12px 20px 0',
            padding: '10px 14px',
            borderRadius: 8,
            border: '1px solid rgba(249,115,22,0.35)',
            background: 'rgba(249,115,22,0.08)',
            fontSize: 12,
            color: 'var(--accent-orange)',
            lineHeight: 1.5,
          }}
        >
          The metric depth model did not produce these numbers, so no deformation
          magnitude is being reported. The risk score below falls back to the
          knowledge-base priors only.
        </div>
      )}

      {/* ── Stats ──────────────────────────────────────────────────────── */}
      <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)' }}>
        <div className="depth-stats-grid">
          <div className="depth-stat-card depth-stat-depth">
            <div className="depth-stat-value">{headlineValue}</div>
            {headlineUnit && <div className="depth-stat-unit">{headlineUnit}</div>}
            <div className="depth-stat-label">{headlineLabel}</div>
            <div
              style={{
                fontSize: 10,
                color: 'var(--text-secondary)',
                marginTop: 6,
                fontWeight: 600,
              }}
            >
              {nothingMeasured ? 'withheld (see reasons below)' : `95% ${intervalLabel(peakInterval)}`}
            </div>
          </div>

          <div className="depth-stat-card depth-stat-volume">
            <div className="depth-stat-value">
              {nothingMeasured ? '—' : (totalVol ?? 0).toFixed(2)}
            </div>
            {!nothingMeasured && <div className="depth-stat-unit">cm³</div>}
            <div className="depth-stat-label">Total Volume</div>
          </div>

          <div className="depth-stat-card depth-stat-count">
            <div className="depth-stat-value">
              {measured}
              <span style={{ fontSize: 16, opacity: 0.5 }}>/{analyzed}</span>
            </div>
            <div className="depth-stat-unit">regions</div>
            <div className="depth-stat-label">Damages Measured</div>
          </div>

          <div className="depth-stat-card depth-stat-time">
            <div className="depth-stat-value">{(inferenceMs / 1000).toFixed(1)}</div>
            <div className="depth-stat-unit">sec</div>
            <div className="depth-stat-label">Inference Time</div>
          </div>
        </div>

        {/* Transparency strip: where the scale came from */}
        <div
          style={{
            marginTop: 12,
            display: 'flex',
            gap: 16,
            flexWrap: 'wrap',
            fontSize: 11,
            color: 'var(--text-secondary)',
            fontFamily: 'var(--font-mono, monospace)',
          }}
        >
          <span>
            scale: <b style={{ color: 'var(--text-secondary)' }}>{scaleSource ?? 'n/a'}</b>
          </span>
          <span>
            f:{' '}
            <b>{focalPx !== null ? `${focalPx.toFixed(0)} px` : 'assumed'}</b>
          </span>
          <span>
            s_px:{' '}
            <b>{sPx !== null ? `${sPx.toExponential(2)} m/px` : 'n/a'}</b>
          </span>
        </div>
      </div>

      {/* ── Reasons the magnitudes were withheld ───────────────────────── */}
      {warnings.length > 0 && (
        <div
          style={{
            padding: '12px 20px',
            borderBottom: '1px solid var(--border)',
            background: 'rgba(234,179,8,0.05)',
          }}
        >
          <h4 style={{ fontSize: 13, fontWeight: 700, marginBottom: 8 }}>
            ⚠️ Measurement Notes ({warnings.length})
          </h4>
          <ul style={{ margin: 0, paddingLeft: 18, fontSize: 12, lineHeight: 1.7 }}>
            {warnings.slice(0, 8).map((w, i) => (
              <li key={i} style={{ color: 'var(--text-secondary)' }}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* ── Visualizations ─────────────────────────────────────────────── */}
      {(depthB64 || overlayB64 || sideBySideB64) && (
        <div style={{ padding: '20px', borderBottom: '1px solid var(--border)' }}>
          <h4
            style={{
              fontSize: 14,
              fontWeight: 700,
              marginBottom: 16,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
            }}
          >
            🎨 Depth Map Visualizations
          </h4>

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
                  <span
                    style={{
                      display: 'inline-block',
                      width: 10,
                      height: 10,
                      borderRadius: 2,
                      background: 'linear-gradient(135deg, #000004, #bc3754, #fcffa4)',
                      marginRight: 6,
                    }}
                  />
                  Depth Map (Inferno)
                </div>
                <img
                  src={`data:image/jpeg;base64,${depthB64}`}
                  alt="Depth Map"
                  className="depth-comparison-img"
                  style={{ border: '2px solid var(--accent-cyan)' }}
                />
              </div>
            )}
          </div>

          {(overlayB64 || overlay30B64) && (
            <div style={{ marginBottom: 20 }}>
              <h4
                style={{
                  fontSize: 13,
                  fontWeight: 600,
                  marginBottom: 12,
                  color: 'var(--text-secondary)',
                }}
              >
                🔬 Depth Overlay Blends
              </h4>
              <div className="depth-comparison">
                {overlayB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">50% Blend</div>
                    <img
                      src={`data:image/jpeg;base64,${overlayB64}`}
                      alt="50% Overlay"
                      className="depth-comparison-img"
                      style={{ border: '2px solid var(--accent-purple)' }}
                    />
                  </div>
                )}
                {overlay30B64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">30% Blend (Subtle)</div>
                    <img
                      src={`data:image/jpeg;base64,${overlay30B64}`}
                      alt="30% Overlay"
                      className="depth-comparison-img"
                      style={{ border: '2px solid var(--accent-green)' }}
                    />
                  </div>
                )}
              </div>
            </div>
          )}

          {(contoursB64 || depth3DB64 || heatmapB64) && (
            <div style={{ marginBottom: 20 }}>
              <h4
                style={{
                  fontSize: 13,
                  fontWeight: 600,
                  marginBottom: 12,
                  color: 'var(--text-secondary)',
                }}
              >
                🌊 Advanced Depth Analysis
              </h4>
              <div className="depth-comparison">
                {contoursB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">Depth Contours</div>
                    <img
                      src={`data:image/jpeg;base64,${contoursB64}`}
                      alt="Contours"
                      className="depth-comparison-img"
                      style={{ border: '2px solid var(--accent-orange)' }}
                    />
                  </div>
                )}
                {depth3DB64 && (
                  <div className="depth-comparison-item">
                    <div className="depth-comparison-label">3D Depth Highlight</div>
                    <img
                      src={`data:image/jpeg;base64,${depth3DB64}`}
                      alt="3D Highlight"
                      className="depth-comparison-img"
                      style={{ border: '2px solid var(--accent-purple-light)' }}
                    />
                  </div>
                )}
              </div>
            </div>
          )}

          {heatmapB64 && (
            <div style={{ marginTop: 16 }}>
              <div className="depth-comparison-label" style={{ marginBottom: 8 }}>
                🔥 Depth Heatmap with Damage Annotations
              </div>
              <img
                src={`data:image/jpeg;base64,${heatmapB64}`}
                alt="Annotated Heatmap"
                style={{
                  width: '100%',
                  maxHeight: 500,
                  objectFit: 'contain',
                  borderRadius: 12,
                  border: '2px solid var(--accent-red)',
                }}
              />
            </div>
          )}

          {sideBySideB64 && (
            <div style={{ marginTop: 16 }}>
              <div className="depth-comparison-label" style={{ marginBottom: 8 }}>
                📊 Side-by-Side Comparison
              </div>
              <img
                src={`data:image/jpeg;base64,${sideBySideB64}`}
                alt="Side by Side"
                style={{
                  width: '100%',
                  maxHeight: 400,
                  objectFit: 'contain',
                  borderRadius: 12,
                  border: '2px solid var(--border)',
                }}
              />
            </div>
          )}
        </div>
      )}

      {/* ── Per-damage table ───────────────────────────────────────────── */}
      {perDamage.length > 0 && (
        <div style={{ padding: '20px' }}>
          <h4 style={{ fontSize: 14, fontWeight: 700, marginBottom: 6 }}>
            📊 Per-Damage Depth Analysis
          </h4>
          <p style={{ fontSize: 11, color: 'var(--text-secondary)', marginBottom: 14 }}>
            An em dash means the module measured the region but declined to publish a
            magnitude — the grade explains why.
          </p>
          <div className="damage-depth-table-container">
            <table className="damage-depth-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Type</th>
                  <th>Part</th>
                  <th>Depth (mm)</th>
                  <th>95% Interval</th>
                  <th>Volume (cm³)</th>
                  <th>Area (mm²)</th>
                  <th>Grade</th>
                </tr>
              </thead>
              <tbody>
                {perDamage.map((pd, i) => {
                  const published = pd.published === true
                  const g = (pd.grade as string) ?? 'UNAVAILABLE'
                  const pixels = asNum(pd.num_pixels)
                  const refPixels = asNum(pd.num_reference_pixels)
                  const conf = asNullableNum(pd.confidence)

                  return (
                    <tr key={i}>
                      <td style={{ fontWeight: 700, color: 'var(--accent-purple-light)' }}>
                        {asNum(pd.damage_index, i)}
                      </td>
                      <td>
                        {String(pd.damage_type ?? damages[i]?.damage_type ?? '—')}
                      </td>
                      <td>{String(pd.part ?? damages[i]?.part ?? '—')}</td>
                      <td>
                        {published ? magnitude(pd.deformation_depth_mm, '', 2) : '—'}
                        {published && <CrossSectionChart profile={pd.cross_section_profile} />}
                      </td>
                      <td>{published ? intervalLabel(pd.interval_mm) : '—'}</td>
                      <td>{published ? magnitude(pd.damage_volume_cm3, '', 2) : '—'}</td>
                      <td>{published ? magnitude(pd.affected_area_mm2, '', 0) : '—'}</td>
                      <td>
                        <span style={chipStyle(g)}>{chipFor(g).label}</span>
                        <div
                          style={{
                            fontSize: 9,
                            color: 'var(--text-secondary)',
                            marginTop: 4,
                          }}
                        >
                          {pixels}px · {refPixels}px ref
                          {conf !== null ? ` · c=${conf.toFixed(2)}` : ''}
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

      {/* ── Empty state ────────────────────────────────────────────────── */}
      {perDamage.length === 0 && (
        <div style={{ padding: '24px 20px', textAlign: 'center', color: 'var(--text-secondary)' }}>
          <div style={{ fontSize: 13, fontWeight: 700, marginBottom: 6 }}>
            No damage regions supplied
          </div>
          <div style={{ fontSize: 12 }}>
            M5 measures damage regions produced by M4 — with none to measure, there is
            nothing to report.
          </div>
        </div>
      )}
    </div>
  )
}
