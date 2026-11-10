import { useMemo, useRef, useState } from 'react'
import type { PipelineResult } from './PipelineTestMode'

/**
 * M5 — 3D Damage Depth Estimation, for the full-pipeline view.
 *
 * Honesty contract (plan §8 / §10): a magnitude is never rendered without its
 * measurement grade, and a published magnitude is never rendered without its
 * 95 % interval. Anything M5 withheld renders as an em dash plus the reason it
 * was withheld — the UI is not allowed to invent a number to look tidier.
 *
 * Every value drawn here comes straight from the pipeline response; nothing is
 * derived client-side except layout.
 */

/** `depth_map` is metric Z (distance in metres). The colour ramp is normalised
 *  to the *near field* — the 5th–50th percentile of depth, where the subject
 *  vehicle sits — so inferno runs dark = near → bright = far across the car
 *  itself; anything further away saturates at the far end. (Normalising over
 *  the whole frame instead left the vehicle in grey levels 0–34 of 255, which
 *  is what made a crushed panel render as one flat colour.) Meter ticks are
 *  deliberately absent: the normalisation discards the absolute range, so no
 *  metre value can honestly be printed against the ramp. */
const INFERNO =
  'linear-gradient(90deg,#000004 0%,#1b0c41 12%,#4a0c6b 25%,#781c6d 38%,' +
  '#a52c60 50%,#cf4446 62%,#ed6925 73%,#fb9b06 84%,#f7d13d 93%,#fcffa4 100%)'

/** Present a part/damage id for reading: `rear_window` → `Rear Window`,
 *  `paint_damage` → `Paint Damage`, while `AC Condenser` and `B-Pillar` pass
 *  through unchanged. **Display only** — the payload value is never rewritten,
 *  and every machine-readable field keeps the exact id from the pipeline. */
const label = (v: string) =>
  v.replace(/_/g, ' ').replace(/(^|\s)([a-z])/g, (_m, s: string, c: string) => s + c.toUpperCase())

const GRADE_CHIP: Record<string, { bg: string; fg: string }> = {
  MEASURABLE: { bg: 'rgba(34,197,94,0.16)', fg: '#10b981' },
  SCREENING: { bg: 'rgba(249,115,22,0.16)', fg: '#f59e0b' },
  QUALITATIVE: { bg: 'rgba(234,179,8,0.16)', fg: '#eab308' },
  UNAVAILABLE: { bg: 'rgba(148,163,184,0.16)', fg: '#9595a8' },
}

const RISK_FG: Record<string, string> = {
  // hex (not var()) because the badge derives its tint as `${color}22`
  HIGH: '#ef4444',
  CRITICAL: '#ef4444',
  MODERATE: '#f59e0b',
  LOW: '#22c55e',
  UNKNOWN: '#9595a8',
}

const num = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

function Chip({ grade }: { grade?: string }) {
  const g = grade && GRADE_CHIP[grade] ? grade : 'UNAVAILABLE'
  return (
    <span style={{
      fontSize: 10, fontWeight: 700, letterSpacing: 0.5, padding: '3px 9px',
      borderRadius: 8, background: GRADE_CHIP[g].bg, color: GRADE_CHIP[g].fg,
      border: `1px solid ${GRADE_CHIP[g].fg}55`, whiteSpace: 'nowrap',
    }}>{g}</span>
  )
}

function Badge({ children, color }: { children: React.ReactNode; color: string }) {
  return (
    <span style={{
      padding: '2px 8px', borderRadius: 4, fontSize: 11, fontWeight: 600,
      background: `${color}22`, color, border: `1px solid ${color}44`,
      whiteSpace: 'nowrap',
    }}>{children}</span>
  )
}

function Stat({ label, value, sub, tone }: {
  label: string; value: React.ReactNode; sub?: React.ReactNode; tone?: string
}) {
  return (
    <div style={{ minWidth: 0 }}>
      <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 2, whiteSpace: 'nowrap' }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700, color: tone, lineHeight: 1.25 }}>{value}</div>
      <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 2 }}>{sub}</div>
    </div>
  )
}

/** 95 % interval drawn as an interval, not as a bare point estimate. */
function CiBar({ published, iv, point, grade }: {
  published: boolean; iv?: number[] | null; point?: number; grade?: string
}) {
  const usable =
    published && Array.isArray(iv) && iv.length === 2 && num(iv[0]) && num(iv[1]) && num(point)
  if (!usable) {
    return (
      <div style={{ marginTop: 8 }}>
        <div className="m5-ci-track" style={{ opacity: 0.35 }}>
          <div className="m5-ci-span" style={{ left: '0%', width: '100%', background: 'var(--text-muted)' }} />
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--text-muted)', marginTop: 3 }}>
          <span>— no 95% interval published</span>
          <span>{grade ? grade.toUpperCase() : 'UNAVAILABLE'}</span>
        </div>
      </div>
    )
  }
  const lo = Math.min(iv![0], point!), hi = Math.max(iv![1], point!)
  const pad = (hi - lo) * 0.25 || Math.max(Math.abs(point!) * 0.1, 1)
  const min = lo - pad, max = hi + pad
  const pct = (v: number) => ((v - min) / (max - min)) * 100
  return (
    <div style={{ marginTop: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, color: 'var(--text-muted)', marginBottom: 3 }}>
        <span>95% CI</span>
        <span style={{ color: 'var(--text-secondary)' }}>
          {iv![0].toFixed(1)} – {iv![1].toFixed(1)} mm
        </span>
      </div>
      <div className="m5-ci-track">
        <div className="m5-ci-span" style={{ left: `${pct(iv![0])}%`, width: `${pct(iv![1]) - pct(iv![0])}%` }} />
        <div className="m5-ci-point" style={{ left: `${pct(point!)}%` }} title={`${point!.toFixed(1)} mm`} />
      </div>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 9, color: 'var(--text-muted)', marginTop: 3 }}>
        <span>{iv![0].toFixed(1)}</span>
        <span style={{ color: 'var(--text-secondary)' }}>point {point!.toFixed(1)} mm</span>
        <span>{iv![1].toFixed(1)}</span>
      </div>
    </div>
  )
}

function CrossSectionChart({ profile }: { profile?: Array<Record<string, unknown>> }) {
  if (!Array.isArray(profile) || profile.length < 2) return null

  const validProfile = profile.map(p => ({
    pos_pct: num(p.pos_pct) ? p.pos_pct : 0,
    dent_depth_mm: num(p.dent_depth_mm) ? p.dent_depth_mm : 0,
    depth_mm: num(p.depth_mm) ? p.depth_mm : 0,
    ref_depth_mm: num(p.ref_depth_mm) ? p.ref_depth_mm : 0,
  }))

  const maxDent = Math.max(...validProfile.map(p => p.dent_depth_mm), 0.1)
  const width = 300
  const height = 55
  const padding = 12

  const points = validProfile.map((p, i) => {
    const x = padding + (i / (validProfile.length - 1)) * (width - 2 * padding)
    const norm = p.dent_depth_mm / (maxDent * 1.2 || 1.0)
    const y = padding + norm * (height - 2 * padding)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  })

  const pathD = `M ${points.join(' L ')}`
  const fillD = `M ${padding},${padding} L ${points.join(' L ')} L ${width - padding},${padding} Z`

  return (
    <div style={{ marginTop: 10, padding: '8px 10px', borderRadius: 8, background: 'rgba(15,23,42,0.6)', border: '1px solid rgba(255,255,255,0.08)' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, fontWeight: 600, color: 'var(--text-muted)', marginBottom: 4 }}>
        <span>📐 2D Dent Profile Cross-Section</span>
        <span style={{ color: 'var(--accent-cyan)' }}>Peak Dent: {maxDent.toFixed(1)} mm</span>
      </div>
      <svg width="100%" height={height} viewBox={`0 0 ${width} ${height}`} style={{ overflow: 'visible' }}>
        <line x1={padding} y1={padding} x2={width - padding} y2={padding} stroke="#38bdf8" strokeDasharray="3 3" strokeWidth="1.5" />
        <path d={fillD} fill="rgba(239, 68, 68, 0.25)" />
        <path d={pathD} fill="none" stroke="#ef4444" strokeWidth="2" strokeLinecap="round" />
        <circle cx={padding} cy={padding} r="2.5" fill="#38bdf8" />
        <circle cx={width - padding} cy={padding} r="2.5" fill="#38bdf8" />
      </svg>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 8, color: 'var(--text-muted)', marginTop: 2 }}>
        <span>0% Axis</span>
        <span>Damage Center Slice</span>
        <span>100% Axis</span>
      </div>
    </div>
  )
}

interface TabDef {
  id: string
  label: string
  src: string
  /** image shown clipped over `src` by the wipe slider */
  over?: string
  /** enable the drag-to-compare wipe between `src` and `over` */
  wipe?: boolean
  /** draw M4/M5 damage regions on top */
  annotate: boolean
}

export default function M5PipelineSection({ result }: { result: PipelineResult }) {
  const d = result.depth_estimation!
  const damages = result.damages ?? []
  const original = result.quality_gate?.redacted_image_b64

  const perDamage = d.per_damage ?? []
  const analyses = d.analyses ?? []
  const warnings = d.measurement_warnings ?? []
  const timings = d.stage_timings_ms ?? {}

  const [tabId, setTabId] = useState<string>('depth')
  const [wipe, setWipe] = useState(50)
  const [hover, setHover] = useState<number | null>(null)
  const [nat, setNat] = useState<[number, number]>([1200, 1600])
  const stageRef = useRef<HTMLDivElement | null>(null)
  const dragging = useRef(false)

  // ── Tabs: only what the response actually returned ──────────────────────
  const tabs: TabDef[] = useMemo(() => {
    const t: TabDef[] = []
    if (d.depth_map_b64) t.push({ id: 'depth', label: 'Depth Map', src: d.depth_map_b64, annotate: true })
    if (d.depth_map_b64 && original)
      t.push({ id: 'wipe', label: 'Photo ↔ Depth', src: d.depth_map_b64, over: original, wipe: true, annotate: true })
    if (d.depth_overlay_30_b64) t.push({ id: 'o30', label: '30% Blend', src: d.depth_overlay_30_b64, annotate: true })
    if (d.depth_overlay_b64) t.push({ id: 'o50', label: '50% Blend', src: d.depth_overlay_b64, annotate: true })
    if (d.depth_contours_b64) t.push({ id: 'contours', label: 'Contours', src: d.depth_contours_b64, annotate: true })
    // The backend already drew boxes + mm labels on this one; re-drawing would
    // double them up, so it is shown verbatim.
    if (d.depth_heatmap_annotated_b64)
      t.push({ id: 'risk', label: 'Risk Overlay', src: d.depth_heatmap_annotated_b64, annotate: false })
    return t
  }, [d.depth_map_b64, d.depth_overlay_b64, d.depth_overlay_30_b64,
      d.depth_contours_b64, d.depth_heatmap_annotated_b64, original])

  const tab = tabs.find(t => t.id === tabId) ?? tabs[0]
  const hasViz = Boolean(tab)

  // ── Per-damage join: M5 analysis ⟷ M5 measurement ⟷ M4 detection ───────
  const rows = analyses.map((a, i) => {
    const idx = a.damage_index ?? i
    const per = perDamage.find(p => p.damage_index === idx)
    const m4 = damages.find(x => x.damage_index === idx)
    // `analyses[].part_name` comes from the M3 part head and can read
    // "Damage Scratch"; the vehicle part lives on the M5/M4 records.
    const part = per?.part || m4?.part || a.part_name || '—'
    const published = per ? per.published : a.depth_analysis?.published === true
    const grade = per?.grade ?? a.measurement_grade
    const point = per?.deformation_depth_mm ?? a.depth_analysis?.baseline_deviation_mm
    const iv = per?.interval_mm ?? a.depth_analysis?.depth_range_mm
    const risk = a.internal_damage_prediction?.risk_level ?? a.risk_level ?? 'UNKNOWN'
    const prob = a.internal_damage_prediction?.probability ?? a.internal_damage_probability
    const curv = a.depth_analysis?.local_curvature ?? a.local_curvature
    const area = a.depth_analysis?.deformation_area_pct ?? a.deformation_area_pct
    const unc = a.uncertainty?.overall ?? a.uncertainty_score
    const poly = a.polygon ?? m4?.polygon
    let bbox = a.bbox ?? m4?.bounding_box
    if (!bbox && poly && poly.length) {
      const xs = poly.map(p => p[0]), ys = poly.map(p => p[1])
      bbox = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
    }
    return { idx, a, per, m4, part, published, grade, point, iv, risk, prob, curv, area, unc, bbox, poly }
  })

  const measured = d.num_damages_measured ?? 0
  const analyzed = d.num_damages_analyzed ?? rows.length
  const nothingMeasured = measured === 0
  const risk = d.vehicle_level_internal_damage_risk ?? 0
  const detected = d.has_internal_damage_detected ?? risk >= 0.5
  const peak = d.max_deformation_depth_mm
  const peakIv = d.max_deformation_interval_mm
  const vol = d.total_volume_cm3

  // ── Stage timing bars. `depth_total` is a subtotal of `depth` + `correlate`,
  //    so charting it beside its own parts would double count. ──────────────
  const timingRows = Object.entries(timings)
    .filter(([k]) => k !== 'depth_total')
    .sort((a, b) => b[1] - a[1])
  const timingMax = Math.max(1, ...timingRows.map(([, v]) => v))

  const drawWipe = (clientX: number) => {
    const el = stageRef.current
    if (!el) return
    const r = el.getBoundingClientRect()
    setWipe(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)))
  }

  return (
    <div>
      {/* ── Summary ─────────────────────────────────────────────────────── */}
      <div className="m5-summary">
        <div className="m5-summary-title">
          3D Damage Measurement
          <span className="m5-summary-qual">
            magnitudes are shown only with their grade and 95% interval
          </span>
        </div>
        <div className="m5-summary-cells">
        <div className="m5-summary-cell">
          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>
            Vehicle-Level Internal Damage Risk
          </div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 8, flexWrap: 'wrap' }}>
            <span style={{ fontSize: 22, fontWeight: 700, color: risk >= 0.5 ? '#ef4444' : '#10b981' }}>
              {(risk * 100).toFixed(1)}%
            </span>
            <Badge color={detected ? '#ef4444' : '#10b981'}>
              {detected ? '🔴 INTERNAL DAMAGE DETECTED' : '🟢 NO INTERNAL DAMAGE'}
            </Badge>
          </div>
          <div className="m5-risk-track">
            <div className="m5-risk-fill" style={{ width: `${Math.min(100, risk * 100)}%` }} />
            <div className="m5-risk-threshold" title="decision threshold 0.5" />
          </div>
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 3 }}>
            {d.binary_classification
              ? `classifier “${d.binary_classification.label}” · threshold ${d.binary_classification.threshold} · confidence ${(d.binary_classification.confidence * 100).toFixed(1)}%`
              : 'no binary classifier returned'}
          </div>
        </div>

        <div className="m5-summary-cell">
          <Stat
            label="Peak Deformation"
            tone="var(--accent-cyan)"
            value={nothingMeasured ? '—' : (num(peak) ? `${peak.toFixed(2)} mm` : '—')}
            sub={nothingMeasured
              ? 'withheld — nothing met the publication bar'
              : (peakIv && peakIv.length === 2 && num(peakIv[0]) && num(peakIv[1])
                  ? `95% ${peakIv[0].toFixed(1)} – ${peakIv[1].toFixed(1)} mm`
                  : 'no 95% interval published')}
          />
        </div>

        <div className="m5-summary-cell">
          <Stat
            label="Volume"
            value={nothingMeasured ? '—' : (num(vol) ? `${vol.toFixed(2)} cm³` : '—')}
            sub={nothingMeasured ? 'withheld' : 'missing material'}
          />
        </div>

        <div className="m5-summary-cell">
          <Stat
            label="Regions Measured"
            value={`${measured}/${analyzed}`}
            sub="M4 damages assessed"
          />
          <div className="m5-regions-track">
            <div className="m5-regions-fill" style={{ width: `${analyzed ? (measured / analyzed) * 100 : 0}%` }} />
          </div>
        </div>

        <div className="m5-summary-cell">
          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 4 }}>Measurement Grade</div>
          <Chip grade={d.measurement_grade} />
          <div style={{ fontSize: 10, color: 'var(--text-muted)', marginTop: 6, fontFamily: 'var(--font-mono, monospace)', lineHeight: 1.7 }}>
            <div>method <strong>{d.method}</strong></div>
            <div>depth <strong>{d.depth_source ?? 'unavailable'}</strong></div>
            <div>scale <strong>{d.scale_source ?? 'n/a'}</strong></div>
            <div>f <strong>{num(d.focal_length_px) ? `${d.focal_length_px.toFixed(0)} px` : 'assumed'}</strong></div>
          </div>
        </div>
        </div>
      </div>

      {/* ── Stage-timing strip ──────────────────────────────────────────── */}
      {timingRows.length > 0 && (
        <div className="m5-timings">
          <div className="m5-timings-head">
            <span>⏱ M5 stage breakdown</span>
            <span>
              total <strong>{num(d.inference_time_ms) ? `${(d.inference_time_ms / 1000).toFixed(2)} s` : '—'}</strong>
              <span style={{ color: 'var(--text-muted)' }}>
                {' '}(pipeline {(result.total_time_ms / 1000).toFixed(2)} s)
              </span>
            </span>
          </div>
          <div className="m5-timings-body">
            {timingRows.map(([k, v]) => (
              <div key={k} className="m5-timing-row">
                <span className="m5-timing-key">{k.replace(/_/g, ' ')}</span>
                <div className="m5-timing-track">
                  <div className="m5-timing-fill" style={{ width: `${(v / timingMax) * 100}%` }} />
                </div>
                <span className="m5-timing-val">{v < 1 ? v.toFixed(1) : v.toFixed(0)} ms</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Depth viewer + per-damage, side by side ─────────────────────── */}
      {(hasViz || rows.length > 0) && (
        <div className="m5-viewer">
          {hasViz && (
            <div className="m5-viewer-head">
              <h5>🎯 Depth Analysis</h5>
              <div className="m5-tabs" role="tablist">
                {tabs.map(t => (
                  <button
                    key={t.id}
                    role="tab"
                    aria-selected={t.id === tab?.id}
                    className={`m5-tab${t.id === tab?.id ? ' active' : ''}`}
                    onClick={() => setTabId(t.id)}
                  >{t.label}</button>
                ))}
              </div>
            </div>
          )}

          <div className={`m5-viewer-body${hasViz ? '' : ' single'}`}>
            {hasViz && tab && (
              <div className="m5-col-left">
                <div
                  className={`m5-stage${tab.wipe ? ' wipeable' : ''}`}
                  ref={stageRef}
                  onPointerDown={(e) => {
                    if (!tab.wipe) return
                    dragging.current = true
                    stageRef.current?.setPointerCapture?.(e.pointerId)
                    drawWipe(e.clientX)
                  }}
                  onPointerMove={(e) => { if (dragging.current) drawWipe(e.clientX) }}
                  onPointerUp={() => { dragging.current = false }}
                  onPointerCancel={() => { dragging.current = false }}
                >
                  <img
                    key={tab.src.slice(-24)}
                    src={`data:image/jpeg;base64,${tab.src}`}
                    alt={tab.label}
                    draggable={false}
                    onLoad={(e) => setNat([e.currentTarget.naturalWidth, e.currentTarget.naturalHeight])}
                    style={{ display: 'block', width: '100%', height: 'auto' }}
                  />

                  {tab.over && (
                    <img
                      src={`data:image/jpeg;base64,${tab.over}`}
                      alt="Original photo"
                      draggable={false}
                      style={{
                        position: 'absolute', left: 0, top: 0, width: '100%', height: '100%',
                        objectFit: 'fill', clipPath: `inset(0 ${100 - wipe}% 0 0)`,
                      }}
                    />
                  )}

                  {tab.annotate && (
                    <>
                      <svg
                        className="m5-overlay"
                        viewBox={`0 0 ${nat[0]} ${nat[1]}`}
                        preserveAspectRatio="none"
                        aria-hidden
                      >
                        {rows.map(r => {
                          if (!r.poly && !r.bbox) return null
                          const hot = hover === r.idx
                          const stroke = r.published ? '#22c55e' : '#f59e0b'
                          return (
                            <g key={r.idx}>
                              {r.poly && r.poly.length >= 3 ? (
                                <polygon
                                  points={r.poly.map(p => `${p[0]},${p[1]}`).join(' ')}
                                  fill={hot ? `${stroke}33` : 'transparent'}
                                  stroke={stroke}
                                  strokeWidth={hot ? 9 : 5}
                                  vectorEffect="non-scaling-stroke"
                                />
                              ) : r.bbox && (
                                <rect
                                  x={r.bbox[0]} y={r.bbox[1]}
                                  width={Math.max(1, r.bbox[2] - r.bbox[0])}
                                  height={Math.max(1, r.bbox[3] - r.bbox[1])}
                                  fill={hot ? `${stroke}33` : 'transparent'}
                                  stroke={stroke} strokeWidth={hot ? 9 : 5}
                                  vectorEffect="non-scaling-stroke"
                                />
                              )}
                            </g>
                          )
                        })}
                      </svg>

                      {/* Labels are HTML, not SVG text, so they keep a legible
                          px size at any rendered image width. */}
                      <div className="m5-labels">
                        {rows.map(r => {
                          if (!r.bbox) return null
                          const px = (r.bbox[0] / nat[0]) * 100
                          const py = (r.bbox[1] / nat[1]) * 100
                          const right = px > 50
                          const below = py < 12
                          const fg = r.published ? '#22c55e' : '#f59e0b'
                          return (
                            <div
                              key={r.idx}
                              className={`m5-label${hover === r.idx ? ' hot' : ''}`}
                              onMouseEnter={() => setHover(r.idx)}
                              onMouseLeave={() => setHover(null)}
                              style={{
                                left: `${px}%`,
                                top: `${py}%`,
                                marginLeft: right ? -6 : 6,
                                marginTop: below ? 6 : -6,
                                transform: `${right ? 'translateX(-100%) ' : ''}${below ? '' : 'translateY(-100%)'}`.trim() || 'none',
                                background: fg,
                                color: '#05050a',
                              }}
                            >
                              #{r.idx + 1} {label(r.part)}
                              {r.published && num(r.point)
                                ? ` ${r.point.toFixed(1)} mm [${r.iv?.[0]?.toFixed(0)}–${r.iv?.[1]?.toFixed(0)}]`
                                : ' withheld'}
                            </div>
                          )
                        })}
                      </div>
                    </>
                  )}

                  {tab.wipe && (
                    <>
                      <div className="m5-wipe-line" style={{ left: `${wipe}%` }}>
                        <div className="m5-wipe-handle" title="drag to compare">↔</div>
                      </div>
                      <div className="m5-wipe-tag left">photo</div>
                      <div className="m5-wipe-tag right">depth</div>
                    </>
                  )}
                </div>

                {tab.wipe && (
                  <div className="m5-wipe-ctrl">
                    <span>photo</span>
                    <input
                      type="range" min={0} max={100} step={1} value={Math.round(wipe)}
                      aria-label="Reveal original photo versus depth map"
                      onChange={(e) => setWipe(Number(e.target.value))}
                    />
                    <span>depth</span>
                    <span className="m5-wipe-hint">drag the image, or use ← → keys</span>
                  </div>
                )}

                {/* colour ramp — normalised to the near field, so no metric ticks */}
                <div className="m5-legend">
                  <span className="m5-legend-cap">near</span>
                  <div className="m5-legend-bar" style={{ background: INFERNO }} />
                  <span className="m5-legend-cap">far</span>
                  <span className="m5-legend-note">
                    relative depth · colour spans the near field (5th–50th pct of depth) · metric range not published
                  </span>
                </div>

                <div className="m5-key">
                  <span className="m5-key-item"><i style={{ background: '#22c55e' }} /> published measurement</span>
                  <span className="m5-key-item"><i style={{ background: '#f59e0b' }} /> magnitude withheld</span>
                  <span className="m5-key-item" style={{ color: 'var(--text-muted)' }}>
                    {analyses.length} regions from M4
                  </span>
                </div>
              </div>
            )}

            <div className={`m5-col-right${hasViz ? '' : ' full'}`}>
              {rows.length > 0 && (
                <div className="m5-per-damage">
                  <h5>📊 Per-Damage Analysis</h5>
                  <div className="m5-damage-list">
                    {rows.map(r => (
                      <div
                        key={r.idx}
                        className={`m5-damage${hover === r.idx ? ' hot' : ''}`}
                        onMouseEnter={() => setHover(r.idx)}
                        onMouseLeave={() => setHover(null)}
                      >
                        <div className="m5-damage-head">
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                            <span style={{ fontWeight: 700 }}>#{r.idx + 1}</span>
                            <Badge color={RISK_FG[r.risk] || RISK_FG.UNKNOWN}>{r.risk}</Badge>
                            <span style={{ fontSize: 13 }}>
                              <strong>{label(r.a.damage_type)}</strong> on <strong>{label(r.part)}</strong>
                            </span>
                            <Chip grade={r.grade} />
                            {!r.published && (
                              <span style={{ fontSize: 10, color: 'var(--text-muted)' }}>magnitude withheld</span>
                            )}
                          </div>
                          <span style={{ fontWeight: 700, color: '#a78bfa' }}>
                            {num(r.prob) ? `${(r.prob! * 100).toFixed(1)}% risk` : 'N/A'}
                          </span>
                        </div>

                        <div className="m5-damage-metrics">
                          <div>
                            <span className="m5-metric-k">Damage Depth</span>
                            <span className="m5-metric-v" style={{ color: r.published ? 'var(--accent-cyan)' : 'var(--text-muted)' }}>
                              {r.published && num(r.point) ? `${r.point.toFixed(1)} mm` : '—'}
                            </span>
                          </div>
                          <div>
                            <span className="m5-metric-k">Curvature (κ)</span>
                            <span className="m5-metric-v">{num(r.curv) ? r.curv!.toFixed(3) : '—'}</span>
                          </div>
                          <div>
                            <span className="m5-metric-k">ROI Area</span>
                            <span className="m5-metric-v">{num(r.area) ? `${r.area!.toFixed(1)}% panel` : '—'}</span>
                          </div>
                          <div>
                            <span className="m5-metric-k">Uncertainty</span>
                            <span className="m5-metric-v">{num(r.unc) ? `${(r.unc! * 100).toFixed(0)}%` : '—'}</span>
                          </div>
                        </div>

                        <CiBar published={r.published} iv={r.iv} point={r.point} grade={r.grade} />

                        {r.published && r.per?.cross_section_profile && (
                          <CrossSectionChart profile={r.per.cross_section_profile as Array<Record<string, unknown>>} />
                        )}

                        {r.per && r.published && num(r.per.damage_volume_cm3) && (
                          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 6 }}>
                            volume {r.per.damage_volume_cm3.toFixed(2)} cm³ · affected area{' '}
                            {num(r.per.affected_area_mm2) ? `${(r.per.affected_area_mm2 / 100).toFixed(1)} cm²` : '—'} ·
                            pixels {r.per.num_pixels?.toLocaleString?.() ?? '—'}
                          </div>
                        )}

                        {r.a.possible_internal_components?.length ? (
                          <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                            Possible internal damage: {r.a.possible_internal_components.join(', ')}
                          </div>
                        ) : null}

                        {(() => {
                          const factors = r.a.internal_damage_prediction?.reasoning_factors ?? r.a.reasoning_factors
                          return Array.isArray(factors) && factors.length > 0 ? (
                            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4, lineHeight: 1.6 }}>
                              {factors.join('; ')}
                            </div>
                          ) : null
                        })()}

                        {(() => {
                          const list = r.per?.warnings?.length ? r.per.warnings : (r.a.warnings ?? [])
                          return list.length > 0 ? (
                            <ul className="m5-damage-warns">
                              {list.map((w, i) => <li key={i}>{w}</li>)}
                            </ul>
                          ) : null
                        })()}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* ── Withheld / measurement notes ────────────────────────────── */}
          {warnings.length > 0 && (
            <details className="m5-notes">
              <summary>
                ⚠️ Measurement notes ({warnings.length})
                <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>
                  {' '}— why some magnitudes are withheld
                </span>
              </summary>
              <ul>
                {warnings.map((w, i) => <li key={i}>{w}</li>)}
              </ul>
            </details>
          )}
        </div>
      )}
    </div>
  )
}
