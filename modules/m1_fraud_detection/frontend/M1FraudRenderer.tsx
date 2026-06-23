
interface M1FraudRendererProps {
  out: Record<string, unknown>
  preview?: string
}

export default function M1FraudRenderer({ out, preview }: M1FraudRendererProps) {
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
