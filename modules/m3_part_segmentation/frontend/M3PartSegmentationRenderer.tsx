import OverlayInspector from '../../../frontend/src/components/OverlayInspector'

interface M3PartSegmentationRendererProps {
  out: Record<string, unknown>
  preview?: string
}

export default function M3PartSegmentationRenderer({ out, preview }: M3PartSegmentationRendererProps) {
  return (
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
      <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(124,58,237,0.05)', borderRadius: 8, fontSize: 13, lineHeight: 1.5, color: 'var(--text-muted)' }}>
        <strong style={{ color: 'var(--text-primary)' }}>Part candidates:</strong> numbered outlines match the readable list below; model scores are uncalibrated.
      </div>
      <OverlayInspector imageSrc={preview} parts={Array.isArray(out.parts) ? out.parts as Array<Record<string, unknown>> : []} initialLayer="part" />
    </div>
  )
}
