import { useMemo, useState } from 'react'

type Region = {
  name: string
  kind: 'part' | 'damage'
  confidence?: number
  severity?: string
  box?: number[]
  polygon?: number[][]
}

function pointsFrom(value: unknown): number[][] {
  if (!Array.isArray(value)) return []
  if (value.length && typeof value[0] === 'number') {
    const flat = value.filter((n): n is number => typeof n === 'number')
    const result: number[][] = []
    for (let i = 0; i + 1 < flat.length; i += 2) result.push([flat[i], flat[i + 1]])
    return result
  }
  return value.flatMap((point) => {
    if (Array.isArray(point) && point.length >= 2 && point.every((n) => typeof n === 'number')) return [[point[0] as number, point[1] as number]]
    if (Array.isArray(point)) return pointsFrom(point)
    return []
  })
}

function normalizedRegion(item: Record<string, unknown>, kind: Region['kind']): Region {
  const boxValue = item.bounding_box ?? item.bbox
  const box = Array.isArray(boxValue) && boxValue.length >= 4 ? boxValue.slice(0, 4).map(Number) : undefined
  const polygon = pointsFrom(item.polygon ?? item.mask_polygon ?? item.segmentation)
  return {
    kind,
    name: String(kind === 'part' ? item.name ?? item.part_name ?? 'Vehicle part' : item.damage_class ?? item.damage_type ?? 'Damage'),
    confidence: typeof item.confidence === 'number' ? item.confidence : undefined,
    severity: typeof item.severity === 'string' ? item.severity : undefined,
    box,
    polygon: polygon.length >= 3 ? polygon : undefined,
  }
}

export default function OverlayInspector({ imageSrc, parts = [], damages = [], initialLayer = 'damage' }: {
  imageSrc?: string
  parts?: Array<Record<string, unknown>>
  damages?: Array<Record<string, unknown>>
  initialLayer?: 'part' | 'damage' | 'both'
}) {
  const [layer, setLayer] = useState(initialLayer)
  const regions = useMemo(() => [
    ...parts.map((item) => normalizedRegion(item, 'part')),
    ...damages.map((item) => normalizedRegion(item, 'damage')),
  ], [parts, damages])
  const visible = regions.filter((region) => layer === 'both' || region.kind === layer)
  const [size, setSize] = useState({ width: 1, height: 1 })

  return <section className="overlay-inspector" aria-label="Vehicle annotations">
    <div className="overlay-toolbar">
      <strong>Vehicle annotations</strong>
      <div className="overlay-layer-switch" role="group" aria-label="Annotation layer">
        {(['part', 'damage', 'both'] as const).map((value) => <button key={value} type="button" aria-pressed={layer === value} onClick={() => setLayer(value)}>{value === 'part' ? 'Parts' : value === 'damage' ? 'Damage' : 'Both'}</button>)}
      </div>
    </div>
    {imageSrc ? <div className="overlay-image-wrap">
      <img src={imageSrc} alt="Vehicle evidence with selectable annotation overlay" onLoad={(event) => setSize({ width: event.currentTarget.naturalWidth || 1, height: event.currentTarget.naturalHeight || 1 })} />
      <svg viewBox={`0 0 ${size.width} ${size.height}`} preserveAspectRatio="none" aria-hidden="true">
        {visible.map((region, index) => {
          const color = region.kind === 'part' ? '#a855f7' : '#ef4444'
          const polygon = region.polygon?.map(([x, y]) => `${x},${y}`).join(' ')
          const [x1, y1, x2, y2] = region.box ?? [0, 0, 0, 0]
          return <g key={`${region.kind}-${index}`}>
            {polygon ? <polygon points={polygon} fill={color} fillOpacity="0.13" stroke={color} strokeWidth={Math.max(size.width / 450, 2)} vectorEffect="non-scaling-stroke" /> : region.box ? <rect x={x1} y={y1} width={Math.max(0, x2 - x1)} height={Math.max(0, y2 - y1)} fill={color} fillOpacity="0.08" stroke={color} strokeWidth={Math.max(size.width / 450, 2)} vectorEffect="non-scaling-stroke" /> : null}
            {region.box && <g><circle cx={x1} cy={y1} r={Math.max(size.width / 90, 12)} fill={color} stroke="white" strokeWidth={Math.max(size.width / 700, 1.5)} /><text x={x1} y={y1} textAnchor="middle" dominantBaseline="central" fill="white" fontSize={Math.max(size.width / 55, 12)} fontWeight="700">{index + 1}</text></g>}
          </g>
        })}
      </svg>
    </div> : <p className="overlay-empty">Image preview unavailable for annotations.</p>}
    <div className="overlay-region-list">
      {visible.length ? visible.map((region, index) => <div className="overlay-region" key={`${region.kind}-legend-${index}`}>
        <span className={`overlay-region-index ${region.kind}`}>{index + 1}</span>
        <div><strong>{region.name}</strong><small>{region.kind === 'part' ? 'Part candidate' : `Damage candidate${region.severity ? ` · ${region.severity}` : ''}`}{region.confidence != null ? ` · score ${region.confidence.toFixed(2)}` : ''}</small></div>
      </div>) : <p className="overlay-empty">No {layer === 'both' ? '' : `${layer} `}regions were returned.</p>}
    </div>
  </section>
}
