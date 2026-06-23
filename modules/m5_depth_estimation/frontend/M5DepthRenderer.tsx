
interface M5DepthRendererProps {
  out: Record<string, unknown>
  preview?: string
}

export default function M5DepthRenderer({ out, preview }: M5DepthRendererProps) {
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
