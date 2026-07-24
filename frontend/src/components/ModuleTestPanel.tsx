import { useState, useRef, useCallback, useEffect } from 'react'
import M0PIIMaskRenderer from '../../../modules/m0_quality_gate/frontend/M0PIIMaskRenderer'
import M1FraudRenderer from '../../../modules/m1_fraud_detection/frontend/M1FraudRenderer'
import M3PartSegmentationRenderer from '../../../modules/m3_part_segmentation/frontend/M3PartSegmentationRenderer'
import M4DamageDetectionRenderer from '../../../modules/m4_damage_analysis/frontend/M4DamageDetectionRenderer'
import M5DepthRenderer from '../../../modules/m5_depth_estimation/frontend/M5DepthRenderer'
import M6CostRenderer from '../../../modules/m6_icve_pricing/frontend/M6CostRenderer'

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

  // ⚡ Bolt: Track preview URLs to clean them up properly and prevent memory leaks
  const previewUrls = useRef<string[]>([])

  // Cleanup object URLs on unmount
  useEffect(() => {
    return () => {
      previewUrls.current.forEach(url => URL.revokeObjectURL(url))
    }
  }, [])

  // Check backend connectivity
  useEffect(() => {
    fetch(`${API_BASE}/health`)
      .then(r => setOnline(r.ok))
      .catch(() => setOnline(false))
  }, [])

  const handleFiles = useCallback((files: FileList) => {
    const newFiles = Array.from(files).filter(f => f.type.startsWith('image/'))
    setImages(prev => [...prev, ...newFiles])
    
    // ⚡ Bolt: Use URL.createObjectURL instead of FileReader.readAsDataURL.
    // It's instantaneous, doesn't block the main thread, and avoids huge base64 strings in memory.
    const newPreviews = newFiles.map(file => URL.createObjectURL(file))
    previewUrls.current = [...previewUrls.current, ...newPreviews]
    setPreviews(prev => [...prev, ...newPreviews])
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
    // ⚡ Bolt: Cleanup URLs when clearing all
    previewUrls.current.forEach(url => URL.revokeObjectURL(url))
    previewUrls.current = []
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
                  aria-disabled={isProcessing}
                  onClick={(e) => {
                    e.stopPropagation()
                    if (isProcessing) {
                      e.preventDefault()
                      return
                    }
                    setImages(prev => prev.filter((_, idx) => idx !== i))
                    setPreviews(prev => {
                      // ⚡ Bolt: Revoke the object URL of the removed image to free memory immediately
                      const removedUrl = prev[i]
                      if (removedUrl) URL.revokeObjectURL(removedUrl)
                      return prev.filter((_, idx) => idx !== i)
                    })
                    // Update the ref as well
                    previewUrls.current = previewUrls.current.filter((_, idx) => idx !== i)
                    setResults(prev => prev.filter((_, idx) => idx !== i))
                  }}
                  style={{
                    position: 'absolute', top: 4, right: 4,
                    background: 'rgba(0,0,0,0.65)', color: '#fff',
                    border: 'none', borderRadius: '50%',
                    width: 22, height: 22,
                    cursor: isProcessing ? 'not-allowed' : 'pointer',
                    opacity: isProcessing ? 0.5 : 1,
                    fontSize: 13, lineHeight: '22px', textAlign: 'center', padding: 0,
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

            {/* ── M0 Custom Renderer ── */}
            {module.id === 'M0' && out && <M0PIIMaskRenderer out={out} preview={previews[idx]} />}

            {/* ── M1 Custom Renderer ── */}
            {module.id === 'M1' && out && <M1FraudRenderer out={out} preview={previews[idx]} />}

            {/* ── M3 Custom Renderer ── */}
            {module.id === 'M3' && out && <M3PartSegmentationRenderer out={out} preview={previews[idx]} />}

            {/* ── M4 Custom Renderer ── */}
            {module.id === 'M4' && out && <M4DamageDetectionRenderer out={out} preview={previews[idx]} />}

            {/* ── M5 Custom Renderer ── */}
            {isM5 && out && <M5DepthRenderer out={out} preview={previews[idx]} />}

            {/* ── M6 Custom Renderer ── */}
            {isM6 && out && <M6CostRenderer out={out} />}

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
