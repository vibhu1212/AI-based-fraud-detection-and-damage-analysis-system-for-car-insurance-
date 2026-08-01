import { useState, useRef, useCallback, useEffect } from 'react'

interface PartPrediction {
  name: string
  confidence: number
  inferred?: boolean
  bounding_box?: number[]
}

interface ModelResult {
  status: string
  processing_time_ms: number
  total_parts_detected?: number
  parts: PartPrediction[]
  overlay_image_b64?: string
  model_used?: string
  message?: string
}

const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000/api`

export default function M3ModelPlayground() {
  const [image, setImage] = useState<File | null>(null)
  const [imagePreview, setImagePreview] = useState<string | null>(null)
  const previewUrlRef = useRef<string | null>(null)
  const [dragOver, setDragOver] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)

  const [samples, setSamples] = useState<string[]>([])
  const [selectedSample, setSelectedSample] = useState<string | null>(null)

  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState<{
    surveyor: ModelResult | null
    google: ModelResult | null
    combined: ModelResult | null
  }>({ surveyor: null, google: null, combined: null })

  const [errors, setErrors] = useState<{
    surveyor: string | null
    google: string | null
    combined: string | null
  }>({ surveyor: null, google: null, combined: null })

  useEffect(() => {
    return () => {
      // Cleanup object URL on unmount to prevent memory bloat
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current)
      }
    }
  }, [])

  // Fetch available sample images on mount
  useEffect(() => {
    fetch(`${API_BASE}/modules/M3/samples`)
      .then(res => res.json())
      .then(data => {
        setSamples(Array.isArray(data) ? data : [])
        // Select first sample by default if available
        if (Array.isArray(data) && data.length > 0) {
          setSelectedSample(data[0])
        }
      })
      .catch(err => console.error('Failed fetching samples:', err))
  }, [])

  const handleKeyDown = (e: React.KeyboardEvent, action: () => void) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault()
      action()
    }
  }

  const handleImageSelect = useCallback((file: File) => {
    setImage(file)
    setSelectedSample(null) // Clear preset sample selection when uploading a custom file
    setResults({ surveyor: null, google: null, combined: null })
    setErrors({ surveyor: null, google: null, combined: null })
    
    // Cleanup previous object URL to prevent memory leak
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
    }

    // Performance optimization: URL.createObjectURL is instantaneous and non-blocking
    // compared to FileReader.readAsDataURL which blocks the main thread with base64 encoding
    const newPreviewUrl = URL.createObjectURL(file)
    previewUrlRef.current = newPreviewUrl
    setImagePreview(newPreviewUrl)
  }, [])

  const handleSampleSelect = useCallback((sampleName: string) => {
    setSelectedSample(sampleName)
    setImage(null) // Clear custom uploaded image

    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current)
      previewUrlRef.current = null
    }
    setImagePreview(null)

    setResults({ surveyor: null, google: null, combined: null })
    setErrors({ surveyor: null, google: null, combined: null })
  }, [])

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault()
    setDragOver(false)
    const file = e.dataTransfer.files?.[0]
    if (file && file.type.startsWith('image/')) {
      handleImageSelect(file)
    }
  }, [handleImageSelect])

  const runComparison = useCallback(async () => {
    if (!image && !selectedSample) return
    setLoading(true)
    setResults({ surveyor: null, google: null, combined: null })
    setErrors({ surveyor: null, google: null, combined: null })

    const models = [
      { id: 'surveyor', label: 'Surveyor Model (Model 1)' },
      { id: 'google', label: 'Public/Google Model (Model 2)' },
      { id: 'combined', label: 'Combined Model (Model 3)' }
    ]

    await Promise.all(
      models.map(async (model) => {
        try {
          let res;
          if (image) {
            const fd = new FormData()
            fd.append('files', image)
            res = await fetch(`${API_BASE}/modules/M3/process?model_select=${model.id}`, {
              method: 'POST',
              body: fd
            })
          } else {
            res = await fetch(`${API_BASE}/modules/M3/process_sample?sample_name=${encodeURIComponent(selectedSample!)}&model_select=${model.id}`, {
              method: 'POST'
            })
          }

          if (!res.ok) {
            throw new Error(`HTTP ${res.status}: ${res.statusText}`)
          }

          const data = await res.json()
          
          if (data.status === 'error') {
            throw new Error(data.message || 'Error processing image')
          }

          setResults(prev => ({
            ...prev,
            [model.id]: {
              status: data.output?.status || 'success',
              processing_time_ms: data.processing_time_ms,
              total_parts_detected: data.output?.total_parts_detected || data.output?.parts?.length || 0,
              parts: data.output?.parts || [],
              overlay_image_b64: data.output?.overlay_image_b64,
              model_used: data.output?.model_used || model.label
            }
          }))
        } catch (err: unknown) {
          console.error(`Failed running ${model.label}:`, err)
          setErrors(prev => ({
            ...prev,
            [model.id]: err instanceof Error ? err.message : 'Inference execution failed'
          }))
        }
      })
    )

    setLoading(false)
  }, [image, selectedSample])


  return (
    <div className="module-test-panel">
      <div className="page-header">
        <h2>🏷️ M3 YOLO11l-seg Model Playground</h2>
        <p>Compare and evaluate the three newly trained YOLO11l-seg models side-by-side on surveyor-grade ground truth vs public extraction data.</p>
      </div>

      {/* Quick Test Samples */}
      {samples.length > 0 && (
        <div className="card" style={{ marginBottom: 20 }}>
          <div className="card-header" style={{ borderBottom: '1px solid var(--border)', paddingBottom: 10 }}>
            <h3 style={{ margin: 0, fontSize: 16 }}>🖼️ Quick Evaluation Samples</h3>
            <p style={{ margin: 0, fontSize: 11, color: 'var(--text-muted)' }}>Select one of these pre-loaded custom evaluation images to test the three models instantly.</p>
          </div>
          <div style={{ display: 'flex', gap: 12, overflowX: 'auto', padding: '12px 16px', scrollbarWidth: 'thin' }}>
            {samples.map((sample) => {
              const isSelected = selectedSample === sample;
              return (
                <div
                  key={sample}
                  role="button"
                  tabIndex={0}
                  onClick={() => handleSampleSelect(sample)}
                  onKeyDown={(e) => handleKeyDown(e, () => handleSampleSelect(sample))}
                  style={{
                    flex: '0 0 auto',
                    width: 130,
                    cursor: 'pointer',
                    borderRadius: 8,
                    overflow: 'hidden',
                    border: isSelected ? '2px solid var(--accent-purple-light)' : '1px solid var(--border)',
                    boxShadow: isSelected ? '0 0 12px rgba(167, 139, 250, 0.25)' : 'none',
                    background: 'var(--bg-secondary)',
                    transition: 'all 0.2s ease',
                    position: 'relative'
                  }}
                >
                  <div style={{ height: 80, overflow: 'hidden', background: '#000', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    <img
                      src={`${API_BASE}/modules/M3/samples/${sample}`}
                      alt={sample}
                      style={{ width: '100%', height: '100%', objectFit: 'cover', opacity: isSelected ? 1 : 0.6 }}
                    />
                  </div>
                  <div style={{ padding: '6px 4px', fontSize: 10, textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap', textAlign: 'center', fontWeight: isSelected ? 600 : 400, color: isSelected ? 'var(--text-primary)' : 'var(--text-muted)' }}>
                    {sample}
                  </div>
                  {isSelected && (
                    <div style={{ position: 'absolute', top: 4, right: 4, background: 'var(--accent-purple-light)', color: '#000', borderRadius: '50%', width: 16, height: 16, display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: 9, fontWeight: 'bold' }}>
                      ✓
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Image Upload Zone */}
      <div className="card">
        <div className="card-header">
          <h3>📤 Upload Evaluation Image</h3>
          {(image || selectedSample) && <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{image ? image.name : selectedSample}</span>}
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: imagePreview ? '1.2fr 0.8fr' : '1fr', gap: 16, padding: 16 }}>
          <div
            role="button"
            tabIndex={0}
            aria-label="Upload evaluation image"
            className={`upload-zone ${dragOver ? 'drag-over' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true) }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
            onClick={() => fileInput.current?.click()}
            style={{ padding: '48px 20px', cursor: 'pointer', minHeight: 220, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}
            onKeyDown={(e) => handleKeyDown(e, () => fileInput.current?.click())}
          >
            <div className="upload-icon" style={{ fontSize: 48 }}>🏷️</div>
            <h4 style={{ margin: '12px 0 4px' }}>
              {image ? `✅ Selected: ${image.name}` : selectedSample ? `📋 Preset Sample: ${selectedSample}` : 'Drop evaluation image here or click to upload'}
            </h4>
            <p style={{ fontSize: 12, color: 'var(--text-muted)', margin: 0 }}>
              Supports JPG, PNG, and JPEG. Run parallel inference using Surveyor-trained, Public-trained, and Combined models.
            </p>
            <input
              ref={fileInput}
              type="file"
              accept="image/*"
              style={{ display: 'none' }}
              onChange={(e) => e.target.files?.[0] && handleImageSelect(e.target.files[0])}
            />
          </div>
          
          {imagePreview && (
            <div style={{ border: '1px solid var(--border)', borderRadius: 12, overflow: 'hidden', display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--bg-secondary)', padding: 8 }}>
              <img 
                src={imagePreview} 
                alt="Source Preview" 
                style={{ maxWidth: '100%', maxHeight: 200, borderRadius: 8, objectFit: 'contain' }}
              />
            </div>
          )}
        </div>
        
        <div style={{ padding: '0 16px 16px', display: 'flex', gap: 12, alignItems: 'center' }}>
          <button
            className="btn btn-primary"
            onClick={(e) => {
              if (loading || (!image && !selectedSample)) {
                e.preventDefault()
                return
              }
              runComparison()
            }}
            aria-disabled={loading || (!image && !selectedSample) ? "true" : "false"}
            aria-busy={loading ? "true" : "false"}
            title={(!image && !selectedSample) ? "Upload an image or select a sample first to compare models" : loading ? "Comparison is currently running" : "Run parallel inference to compare models"}
            style={{ fontSize: 15, padding: '12px 28px', opacity: (loading || (!image && !selectedSample)) ? 0.5 : 1, cursor: (loading || (!image && !selectedSample)) ? 'not-allowed' : 'pointer' }}
          >
            {loading ? (
              <>
                <span className="loading-spinner" />
                Running Parallel Inference...
              </>
            ) : (
              <>⚡ Compare Three YOLO11l-seg Models</>
            )}
          </button>
          <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>
            Fires parallel requests to Surveyor-trained, Google-trained, and Combined-trained segmenter models.
          </span>
        </div>
      </div>


      {/* Model Comparisons Grid */}
      {(results.surveyor || results.google || results.combined || loading || errors.surveyor || errors.google || errors.combined) && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 20, marginTop: 12 }}>
          
          {/* SURVEYOR MODEL COLUMN */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div style={{ borderBottom: '1px solid var(--border)', paddingBottom: 12 }}>
              <span className="status-badge ready" style={{ marginBottom: 6 }}>Model 1</span>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: 'var(--accent-purple-light)' }}>📋 Surveyor-Trained</h3>
              <p style={{ margin: 0, fontSize: 11, color: 'var(--text-muted)' }}>Trained on high-quality real surveyor inspection data.</p>
            </div>
            
            {loading && !results.surveyor && (
              <div style={{ padding: '40px 0', textAlign: 'center', color: 'var(--text-secondary)' }}>
                <span className="loading-spinner" style={{ marginBottom: 12 }} /><br/>
                Waiting for model response...
              </div>
            )}
            
            {errors.surveyor && (
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(239, 68, 68, 0.1)', color: 'var(--accent-red)', fontSize: 13 }}>
                ❌ Error: {errors.surveyor}
              </div>
            )}
            
            {results.surveyor && (
              <>
                {results.surveyor.overlay_image_b64 ? (
                  <div style={{ borderRadius: 8, overflow: 'hidden', border: '1px solid var(--border)', background: '#000' }}>
                    <img 
                      src={`data:image/jpeg;base64,${results.surveyor.overlay_image_b64}`} 
                      alt="Surveyor Predictions" 
                      style={{ width: '100%', display: 'block', objectFit: 'contain' }}
                    />
                  </div>
                ) : (
                  <div style={{ height: 200, display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--bg-secondary)', borderRadius: 8, color: 'var(--text-muted)' }}>
                    No overlay image returned
                  </div>
                )}
                
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.surveyor.total_parts_detected}</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Parts Found</div>
                  </div>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.surveyor.processing_time_ms}ms</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Latency</div>
                  </div>
                </div>

                <div>
                  <h4 style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 8 }}>Detected Parts & Confidences</h4>
                  {results.surveyor.parts.length === 0 ? (
                    <p style={{ margin: 0, fontSize: 12, color: 'var(--text-muted)' }}>No parts segmented by this model.</p>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 200, overflowY: 'auto', paddingRight: 4 }}>
                      {results.surveyor.parts.map((p, idx) => (
                        <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 10px', background: 'var(--bg-secondary)', borderRadius: 4, fontSize: 12 }}>
                          <span>{p.name.replace(/_/g, ' ')}</span>
                          <span style={{ fontWeight: 600, color: 'var(--accent-purple-light)' }}>{(p.confidence * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* PUBLIC/GOOGLE MODEL COLUMN */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div style={{ borderBottom: '1px solid var(--border)', paddingBottom: 12 }}>
              <span className="status-badge ready" style={{ marginBottom: 6, background: 'rgba(59, 130, 246, 0.12)', color: 'var(--accent-blue)' }}>Model 2</span>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: 'var(--accent-blue)' }}>📋 Public/Google-Trained</h3>
              <p style={{ margin: 0, fontSize: 11, color: 'var(--text-muted)' }}>Trained on diverse web searches and extracted video data.</p>
            </div>
            
            {loading && !results.google && (
              <div style={{ padding: '40px 0', textAlign: 'center', color: 'var(--text-secondary)' }}>
                <span className="loading-spinner" style={{ marginBottom: 12 }} /><br/>
                Waiting for model response...
              </div>
            )}
            
            {errors.google && (
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(239, 68, 68, 0.1)', color: 'var(--accent-red)', fontSize: 13 }}>
                ❌ Error: {errors.google}
              </div>
            )}
            
            {results.google && (
              <>
                {results.google.overlay_image_b64 ? (
                  <div style={{ borderRadius: 8, overflow: 'hidden', border: '1px solid var(--border)', background: '#000' }}>
                    <img 
                      src={`data:image/jpeg;base64,${results.google.overlay_image_b64}`} 
                      alt="Google Predictions" 
                      style={{ width: '100%', display: 'block', objectFit: 'contain' }}
                    />
                  </div>
                ) : (
                  <div style={{ height: 200, display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--bg-secondary)', borderRadius: 8, color: 'var(--text-muted)' }}>
                    No overlay image returned
                  </div>
                )}
                
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.google.total_parts_detected}</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Parts Found</div>
                  </div>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.google.processing_time_ms}ms</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Latency</div>
                  </div>
                </div>

                <div>
                  <h4 style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 8 }}>Detected Parts & Confidences</h4>
                  {results.google.parts.length === 0 ? (
                    <p style={{ margin: 0, fontSize: 12, color: 'var(--text-muted)' }}>No parts segmented by this model.</p>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 200, overflowY: 'auto', paddingRight: 4 }}>
                      {results.google.parts.map((p, idx) => (
                        <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 10px', background: 'var(--bg-secondary)', borderRadius: 4, fontSize: 12 }}>
                          <span>{p.name.replace(/_/g, ' ')}</span>
                          <span style={{ fontWeight: 600, color: 'var(--accent-blue)' }}>{(p.confidence * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* COMBINED MODEL COLUMN */}
          <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
            <div style={{ borderBottom: '1px solid var(--border)', paddingBottom: 12 }}>
              <span className="status-badge ready" style={{ marginBottom: 6, background: 'rgba(16, 185, 129, 0.12)', color: 'var(--accent-green)' }}>Model 3</span>
              <h3 style={{ margin: 0, fontSize: 16, fontWeight: 700, color: 'var(--accent-green)' }}>📋 Combined-Trained</h3>
              <p style={{ margin: 0, fontSize: 11, color: 'var(--text-muted)' }}>Trained on combined dataset (Surveyor + Public + Video).</p>
            </div>
            
            {loading && !results.combined && (
              <div style={{ padding: '40px 0', textAlign: 'center', color: 'var(--text-secondary)' }}>
                <span className="loading-spinner" style={{ marginBottom: 12 }} /><br/>
                Waiting for model response...
              </div>
            )}
            
            {errors.combined && (
              <div style={{ padding: 12, borderRadius: 8, background: 'rgba(239, 68, 68, 0.1)', color: 'var(--accent-red)', fontSize: 13 }}>
                ❌ Error: {errors.combined}
              </div>
            )}
            
            {results.combined && (
              <>
                {results.combined.overlay_image_b64 ? (
                  <div style={{ borderRadius: 8, overflow: 'hidden', border: '1px solid var(--border)', background: '#000' }}>
                    <img 
                      src={`data:image/jpeg;base64,${results.combined.overlay_image_b64}`} 
                      alt="Combined Predictions" 
                      style={{ width: '100%', display: 'block', objectFit: 'contain' }}
                    />
                  </div>
                ) : (
                  <div style={{ height: 200, display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'var(--bg-secondary)', borderRadius: 8, color: 'var(--text-muted)' }}>
                    No overlay image returned
                  </div>
                )}
                
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.combined.total_parts_detected}</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Parts Found</div>
                  </div>
                  <div style={{ background: 'var(--bg-secondary)', padding: 10, borderRadius: 6, textAlign: 'center' }}>
                    <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--text-primary)' }}>{results.combined.processing_time_ms}ms</div>
                    <div style={{ fontSize: 10, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Latency</div>
                  </div>
                </div>

                <div>
                  <h4 style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 8 }}>Detected Parts & Confidences</h4>
                  {results.combined.parts.length === 0 ? (
                    <p style={{ margin: 0, fontSize: 12, color: 'var(--text-muted)' }}>No parts segmented by this model.</p>
                  ) : (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 200, overflowY: 'auto', paddingRight: 4 }}>
                      {results.combined.parts.map((p, idx) => (
                        <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', padding: '6px 10px', background: 'var(--bg-secondary)', borderRadius: 4, fontSize: 12 }}>
                          <span>{p.name.replace(/_/g, ' ')}</span>
                          <span style={{ fontWeight: 600, color: 'var(--accent-green)' }}>{(p.confidence * 100).toFixed(0)}%</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
