
interface M6CostRendererProps {
  out: Record<string, unknown>
}

const inr = (n: number) => `₹${n.toLocaleString('en-IN')}`
const pct = (n: number) => `${n.toFixed(1)}%`

export default function M6CostRenderer({ out }: M6CostRendererProps) {
  if (out.claim_settlement_ready !== true) {
    return (
      <div className="m6-renderer" role="status" style={{ padding: 20 }}>
        <h3 style={{ marginTop: 0 }}>No verified claim valuation available</h3>
        <p>
          The current image-only estimate path is disabled because it cannot verify the exact vehicle,
          repair scope, current workshop prices, or policy deductions. No settlement amount was produced.
        </p>
        <p style={{ marginBottom: 0, color: 'var(--text-muted)' }}>
          {String(out.reason ?? 'Use a surveyor-confirmed, source-linked repair quote and review the applicable policy.')}
        </p>
      </div>
    )
  }

  const summary   = (out.summary ?? {}) as Record<string, unknown>
  const lineItems = (out.line_items ?? []) as Array<Record<string, unknown>>
  const vehicle   = (out.vehicle ?? {}) as Record<string, unknown>

  const grandTotal  = Number(summary.grand_total_with_gst ?? 0)
  const totalGst    = Number(summary.total_gst ?? 0)
  const totalDep    = Number(summary.total_depreciation ?? 0)
  const settlement  = Number(summary.total_settlement_estimate ?? 0)
  const depthAdj    = summary.depth_adjusted as boolean ?? false
  const severity    = String(out.overall_severity ?? 'N/A')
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
          Severity: {severity} ({sevScore.toFixed(3)})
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
          💰 Cost Breakdown — {dmgCount} damage{dmgCount !== 1 ? 's' : ''} detected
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

      {Boolean(out.overlay_image_b64) && (
        <div style={{ padding: '0 20px 20px', borderTop: '1px solid var(--border)' }}>
          <div style={{ fontSize: 13, fontWeight: 700, margin: '16px 0 12px', color: 'var(--text-secondary)' }}>
            🔍 Annotated Damages Preview
          </div>
          <img 
            src={`data:image/jpeg;base64,${String(out.overlay_image_b64)}`}
            style={{ width: '100%', maxHeight: '450px', objectFit: 'contain', borderRadius: 'var(--radius)', border: '1px solid var(--border)', background: 'var(--bg-primary)' }} 
            alt="Damage Overlay" 
          />
        </div>
      )}
    </div>
  )
}
