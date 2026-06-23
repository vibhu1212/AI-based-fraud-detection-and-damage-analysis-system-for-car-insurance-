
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
      <div style={{ marginBottom: 12, padding: '10px 14px', background: 'rgba(124,58,237,0.05)', borderRadius: 8, fontSize: 12, color: 'var(--text-muted)' }}>
        <strong style={{ color: 'var(--text-primary)' }}>YOLO11m Segmentation:</strong> Trained model detects and segments vehicle parts with bounding boxes and confidence scores
      </div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 16 }}>
        <div>
          <p style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 6, textTransform: 'uppercase', letterSpacing: '0.05em' }}>Original</p>
          {preview && <img src={preview} alt="Original" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />}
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
  )
}
