
interface M4DamageDetectionRendererProps {
  out: Record<string, unknown>
  preview?: string
}

export default function M4DamageDetectionRenderer({ out, preview }: M4DamageDetectionRendererProps) {
  return (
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
      <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(239,68,68,0.05)', borderRadius: 8, fontSize: 13, lineHeight: 1.5, color: 'var(--text-muted)' }}>
        <strong style={{ color: 'var(--text-primary)' }}>Damage candidates:</strong> numbered outlines match the readable list below; confirm each region during surveyor review.
      </div>
      <OverlayInspector imageSrc={preview} parts={Array.isArray(out.parts) ? out.parts as Array<Record<string, unknown>> : []} damages={Array.isArray(out.damages) ? out.damages as Array<Record<string, unknown>> : []} initialLayer="damage" />
    </div>
  )
}
import OverlayInspector from '../../../frontend/src/components/OverlayInspector'
