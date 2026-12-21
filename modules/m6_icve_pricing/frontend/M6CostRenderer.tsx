import { useState } from 'react'

interface M6CostRendererProps {
  out: Record<string, unknown>
}

interface QuoteLineDraft {
  line_id: string
  description: string
  category: 'part' | 'labour' | 'paint' | 'fee' | 'other'
  quantity: string
  unit_price: string
  tax_rate_pct: string
}

interface QuoteDraft {
  quote_reference: string
  provider_name: string
  issued_on: string
  valid_until: string
  vehicle_variant: string
  source_reference: string
  lines: QuoteLineDraft[]
}

const today = () => new Date().toISOString().slice(0, 10)
const inr = (value: unknown) => `₹${Number(value ?? 0).toLocaleString('en-IN', { maximumFractionDigits: 2 })}`
const API_BASE = '/api'

function makeLine(lineId: string, description: string): QuoteLineDraft {
  return { line_id: lineId, description, category: 'other', quantity: '1', unit_price: '', tax_rate_pct: '0' }
}

function makeQuote(lines: QuoteLineDraft[] = [makeLine('repair-1', 'Surveyor-confirmed repair line')]): QuoteDraft {
  return {
    quote_reference: '', provider_name: '', issued_on: today(), valid_until: '',
    vehicle_variant: '', source_reference: '', lines: lines.map(line => ({ ...line })),
  }
}

export default function M6CostRenderer({ out }: M6CostRendererProps) {
  const vehicle = (out.vehicle ?? {}) as Record<string, unknown>
  const scope = (Array.isArray(out.cost_breakdown) ? out.cost_breakdown : []) as Array<Record<string, unknown>>
  const m5ReviewScope = (Array.isArray(out.m5_review_scope) ? out.m5_review_scope : scope.filter(item => item.source_module === 'M5')) as Array<Record<string, unknown>>
  const initialLines = scope.length
    ? scope.map((item, index) => makeLine(
      String(item.line_id ?? `damage-${String(item.damage_index ?? index + 1)}`),
      String(item.description ?? `Confirm ${String(item.part ?? 'component')} repair scope`),
    ))
    : [makeLine('repair-1', 'Surveyor-confirmed repair line')]
  const [quotes, setQuotes] = useState<QuoteDraft[]>(() => [makeQuote(initialLines)])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [calculation, setCalculation] = useState<Record<string, unknown> | null>(null)
  const status = String(out.estimate_status ?? out.status ?? 'scope unavailable').replace(/_/g, ' ')

  const updateQuote = (quoteIndex: number, key: keyof Omit<QuoteDraft, 'lines'>, value: string) => {
    setQuotes(current => current.map((quote, index) => index === quoteIndex ? { ...quote, [key]: value } : quote))
    setCalculation(null)
  }

  const updateLine = (quoteIndex: number, lineIndex: number, key: keyof QuoteLineDraft, value: string) => {
    setQuotes(current => current.map((quote, index) => index === quoteIndex
      ? { ...quote, lines: quote.lines.map((line, row) => row === lineIndex ? { ...line, [key]: value } : line) }
      : quote))
    setCalculation(null)
  }

  const addQuote = () => {
    setQuotes(current => [...current, makeQuote(current[0]?.lines ?? initialLines)])
    setCalculation(null)
  }

  const addLine = () => {
    const lineId = `repair-${Date.now()}`
    setQuotes(current => current.map(quote => ({
      ...quote,
      lines: [...quote.lines, makeLine(lineId, 'Reviewer-confirmed repair line')],
    })))
    setCalculation(null)
  }

  const removeLine = (lineId: string) => {
    setQuotes(current => current.map(quote => ({
      ...quote,
      lines: quote.lines.length > 1 ? quote.lines.filter(line => line.line_id !== lineId) : quote.lines,
    })))
    setCalculation(null)
  }

  const submitQuotes = async (event: React.FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    setCalculation(null)
    try {
      const response = await fetch(`${API_BASE}/modules/M6/quote`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ quotes: quotes.map(quote => ({
          ...quote,
          valid_until: quote.valid_until || null,
          currency: 'INR',
          lines: quote.lines.map(line => ({ ...line, quantity: Number(line.quantity), unit_price: Number(line.unit_price), tax_rate_pct: Number(line.tax_rate_pct) })),
        })) }),
      })
      const body = await response.json().catch(() => null) as Record<string, unknown> | null
      if (!response.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : `Quote calculation failed (HTTP ${response.status})`)
      setCalculation(body)
    } catch (cause) {
      const message = cause instanceof Error ? cause.message : 'Quote calculation failed'
      setError(message === 'Failed to fetch' ? 'Could not reach the local M6 quote calculator.' : message)
    } finally {
      setBusy(false)
    }
  }

  const observedRange = calculation?.observed_quote_range_inr as Record<string, unknown> | null | undefined
  const resultQuotes = (calculation?.quotes ?? []) as Array<Record<string, unknown>>
  const estimatedRange = out.estimated_range_inr as Record<string, unknown> | null | undefined
  const rangeLabel = calculation
    ? (observedRange ? 'Reviewer quote range takes priority' : 'Reviewer supplied quote takes priority')
    : 'Initial indicative repair range'

  return (
    <div className="m6-renderer" style={{ display: 'grid', gap: 14 }}>
      <section style={{ padding: 16, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg-secondary)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className={`status-badge ${scope.length ? 'pending' : 'error'}`}><span className="status-dot" /> {status}</span>
          <strong>{String(vehicle.display_name ?? vehicle.vehicle_type ?? 'Vehicle identity needs review')}</strong>
          {typeof vehicle.confidence === 'number' && <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>M2 confidence {(vehicle.confidence * 100).toFixed(1)}%</span>}
        </div>
        <p style={{ margin: '10px 0 0', fontSize: 13, lineHeight: 1.5 }}>
          {String(out.reason ?? 'Review the detected repair scope and enter current source-linked workshop/OEM quotations.')}
        </p>
        <p style={{ margin: '8px 0 0', fontSize: 12, color: 'var(--text-muted)' }}>
          The model does not know the exact vehicle variant or repair action. Confirm the findings before comparing prices. M6 reports quote arithmetic, not claim settlement.
        </p>
      </section>

      {estimatedRange && (
        <section role="status" style={{ padding: 16, border: '1px solid var(--warning)', borderRadius: 8, background: 'var(--bg-secondary)' }}>
          <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>{rangeLabel} · India public guide · as of {String(out.as_of_date ?? 'date unavailable')}</div>
          <div style={{ marginTop: 4, fontSize: 24, fontWeight: 800 }}>
            {calculation && observedRange
              ? `${inr(observedRange.low_inr)} – ${inr(observedRange.high_inr)}`
              : calculation && resultQuotes[0]
                ? inr(resultQuotes[0].quote_total_inr)
                : `${inr(estimatedRange.low_inr)} – ${inr(estimatedRange.high_inr)}`}
          </div>
          {calculation && (
            <div style={{ marginTop: 5, fontSize: 12, color: 'var(--text-muted)' }}>
              Quote arithmetic is shown as the operative amount. The initial guide range below remains for comparison.
            </div>
          )}
          <div style={{ marginTop: 8, fontSize: 12, color: 'var(--text-muted)' }}>
            Broad indicative guide range, not a vehicle-specific quote. Confirm model variant, city, repair versus replacement, and hidden damage.
          </div>
        </section>
      )}

      {scope.some(item => item.source_module !== 'M5') && (
        <section style={{ padding: 16, border: '1px solid var(--border)', borderRadius: 8 }}>
          <h4 style={{ margin: '0 0 10px' }}>M4 visible-damage suggestions ({scope.filter(item => item.source_module !== 'M5').length})</h4>
          <div style={{ display: 'grid', gap: 8 }}>
            {scope.filter(item => item.source_module !== 'M5').map((item, index) => (
              <div key={String(item.damage_index ?? index)} style={{ padding: 10, borderRadius: 6, background: 'var(--bg-secondary)', fontSize: 13 }}>
                <strong>{String(item.part ?? 'Unconfirmed component')}</strong> · {String(item.damage_type ?? 'unclassified damage')}
                <div style={{ color: 'var(--text-muted)', marginTop: 4 }}>
                  {item.severity ? `Severity suggestion: ${String(item.severity)} · ` : ''}
                  {typeof item.confidence === 'number' ? `Model confidence: ${(item.confidence * 100).toFixed(1)}% · ` : ''}
                  Confirm whether to repair, replace, paint, or inspect further.
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {m5ReviewScope.length > 0 && (
        <section style={{ padding: 16, border: '1px solid var(--warning)', borderRadius: 8 }}>
          <h4 style={{ margin: '0 0 5px' }}>M5 possible internal damage · physical confirmation required ({m5ReviewScope.length})</h4>
          <p style={{ margin: '0 0 10px', fontSize: 12, color: 'var(--text-muted)' }}>
            These are M5 inspection suggestions, not confirmed damage or costs. They are included as quote fields so a reviewer can confirm, edit, remove, and price them after inspection.
          </p>
          <div style={{ display: 'grid', gap: 8 }}>
            {m5ReviewScope.map((item, index) => (
              <div key={String(item.line_id ?? index)} style={{ padding: 10, borderRadius: 6, background: 'var(--bg-secondary)', fontSize: 13 }}>
                <strong>{String(item.part ?? 'Unconfirmed internal component')}</strong>
                <div style={{ color: 'var(--text-muted)', marginTop: 4 }}>
                  Associated with {String(item.associated_damage_type ?? 'damage')} at {String(item.associated_part ?? 'unconfirmed area')} · M5 review level {String(item.m5_risk_level ?? 'unspecified')}
                </div>
                <div style={{ marginTop: 4, fontSize: 12 }}>No amount is included until physical inspection confirms this component and a reviewer supplies a quote.</div>
              </div>
            ))}
          </div>
        </section>
      )}

      <form onSubmit={submitQuotes} style={{ padding: 16, border: '1px solid var(--border)', borderRadius: 8, display: 'grid', gap: 14 }}>
        <div>
          <h4 style={{ margin: '0 0 5px' }}>Compare current repair quotations</h4>
          <p style={{ margin: 0, fontSize: 12, color: 'var(--text-muted)' }}>
            Enter the same confirmed line IDs and vehicle variant for each provider. One quote gives a supplied total; two or more distinct source documents produce an observed low-to-high quote range.
          </p>
        </div>

        {quotes.map((quote, quoteIndex) => (
          <fieldset key={quoteIndex} style={{ border: '1px solid var(--border)', borderRadius: 7, padding: 12, minWidth: 0 }}>
            <legend style={{ padding: '0 6px', fontWeight: 700, fontSize: 13 }}>Quotation {quoteIndex + 1}</legend>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 9 }}>
              <label>Workshop / provider<input required maxLength={200} value={quote.provider_name} onChange={e => updateQuote(quoteIndex, 'provider_name', e.target.value)} /></label>
              <label>Quote reference<input required maxLength={120} value={quote.quote_reference} onChange={e => updateQuote(quoteIndex, 'quote_reference', e.target.value)} /></label>
              <label>Exact vehicle variant and year<input required maxLength={200} value={quote.vehicle_variant} onChange={e => updateQuote(quoteIndex, 'vehicle_variant', e.target.value)} placeholder="e.g. make / model / trim / year" /></label>
              <label>Issue date<input required type="date" value={quote.issued_on} onChange={e => updateQuote(quoteIndex, 'issued_on', e.target.value)} /></label>
              <label>Valid until (optional)<input type="date" value={quote.valid_until} onChange={e => updateQuote(quoteIndex, 'valid_until', e.target.value)} /></label>
              <label>Source URL or document reference<input required maxLength={1000} value={quote.source_reference} onChange={e => updateQuote(quoteIndex, 'source_reference', e.target.value)} placeholder="Workshop quote URL or document ID" /></label>
            </div>
            <div style={{ overflowX: 'auto', marginTop: 12 }}>
              <table style={{ width: '100%', minWidth: 760, borderCollapse: 'collapse', fontSize: 12 }}>
                <thead><tr>{['Scope line', 'Category', 'Qty', 'Unit price (₹)', 'Tax %', ''].map(name => <th key={name} style={{ textAlign: 'left', padding: 6, borderBottom: '1px solid var(--border)' }}>{name}</th>)}</tr></thead>
                <tbody>{quote.lines.map((line, lineIndex) => (
                  <tr key={line.line_id}>
                    <td style={{ padding: 5 }}><input required value={line.description} onChange={e => updateLine(quoteIndex, lineIndex, 'description', e.target.value)} /></td>
                    <td style={{ padding: 5 }}><select value={line.category} onChange={e => updateLine(quoteIndex, lineIndex, 'category', e.target.value)}><option value="part">Part</option><option value="labour">Labour</option><option value="paint">Paint</option><option value="fee">Fee</option><option value="other">Other</option></select></td>
                    <td style={{ padding: 5 }}><input required type="number" min="0.01" step="0.01" value={line.quantity} onChange={e => updateLine(quoteIndex, lineIndex, 'quantity', e.target.value)} /></td>
                    <td style={{ padding: 5 }}><input required type="number" min="0.01" step="0.01" value={line.unit_price} onChange={e => updateLine(quoteIndex, lineIndex, 'unit_price', e.target.value)} /></td>
                    <td style={{ padding: 5 }}><input required type="number" min="0" max="100" step="0.01" value={line.tax_rate_pct} onChange={e => updateLine(quoteIndex, lineIndex, 'tax_rate_pct', e.target.value)} /></td>
                    <td style={{ padding: 5 }}><button type="button" className="btn btn-secondary" onClick={() => removeLine(line.line_id)} disabled={quote.lines.length <= 1}>Remove</button></td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </fieldset>
        ))}

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn-secondary" onClick={addLine}>Add quote line</button>
          <button type="button" className="btn btn-secondary" onClick={addQuote} disabled={quotes.length >= 10}>Add comparison quotation</button>
          <button type="submit" className="btn btn-primary" disabled={busy}>{busy ? 'Calculating…' : 'Calculate quote total / range'}</button>
        </div>
        {error && <div role="alert" style={{ color: 'var(--error)', fontSize: 13 }}>{error}</div>}
      </form>

      {calculation && (
        <section role="status" style={{ padding: 16, border: '1px solid var(--border)', borderRadius: 8, background: 'var(--bg-secondary)' }}>
          <h4 style={{ margin: '0 0 10px' }}>{observedRange ? 'Observed source-quote range' : 'Supplied quotation total'}</h4>
          {observedRange ? (
            <div style={{ fontSize: 22, fontWeight: 800 }}>{inr(observedRange.low_inr)} – {inr(observedRange.high_inr)}</div>
          ) : resultQuotes[0] && <div style={{ fontSize: 22, fontWeight: 800 }}>{inr(resultQuotes[0].quote_total_inr)}</div>}
          <div style={{ marginTop: 6, fontSize: 12, color: 'var(--text-muted)' }}>
            {observedRange ? `${String(calculation.source_count)} source documents; matching line IDs and vehicle variant.` : 'One supplied quote only; add another independent current source to calculate an observed range.'}
            {' '}Provider and document authenticity are not independently verified. This is not a settlement amount.
          </div>
          {resultQuotes.map(quote => <div key={String(quote.quote_reference)} style={{ marginTop: 8, fontSize: 12 }}>{String(quote.provider_name)} · {String(quote.quote_reference)} · {inr(quote.quote_total_inr)}</div>)}
          {Array.isArray(calculation.notes) && <ul style={{ marginBottom: 0, fontSize: 12 }}>{calculation.notes.map(note => <li key={String(note)}>{String(note)}</li>)}</ul>}
        </section>
      )}
    </div>
  )
}
