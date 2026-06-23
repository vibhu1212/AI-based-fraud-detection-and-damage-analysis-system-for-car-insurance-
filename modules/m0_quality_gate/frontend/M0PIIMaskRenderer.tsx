
interface M0PIIMaskRendererProps {
  out: Record<string, unknown>
  preview?: string
}

export default function M0PIIMaskRenderer({ out, preview }: M0PIIMaskRendererProps) {
  return (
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
          {preview && <img src={preview} alt="Original" style={{ width: '100%', borderRadius: 8, border: '1px solid var(--border)' }} />}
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
  )
}
