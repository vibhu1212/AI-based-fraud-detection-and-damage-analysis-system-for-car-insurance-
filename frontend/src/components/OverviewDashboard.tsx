interface ModuleInfo {
  id: string
  name: string
  description: string
}

interface Props {
  modules: ModuleInfo[]
  onModuleSelect: (id: string) => void
  onStart: () => void
}

const STEPS = [
  ['01', 'Image intake', 'Upload claim photographs for analysis.'],
  ['02', 'Evidence review', 'Inspect model suggestions, uncertainty, and unavailable steps.'],
  ['03', 'Human decision', 'A surveyor reviews the evidence and prepares the final assessment.'],
]

export default function OverviewDashboard({ modules, onModuleSelect, onStart }: Props) {
  return (
    <div className="desk-page">
      <section className="desk-hero">
        <div className="hero-copy">
          <div className="eyebrow"><span className="eyebrow-line" /> INSURANCE CLAIM REVIEW</div>
          <h1>Evidence first.<br /><em>People decide.</em></h1>
          <p>Review vehicle photographs with a guided AI assessment. Every suggestion remains a draft until an authorized surveyor verifies it.</p>
          <button className="primary-action" onClick={onStart}>Start an assessment <span aria-hidden="true">→</span></button>
        </div>
        <div className="hero-note" aria-label="Decision policy">
          <div className="note-icon" aria-hidden="true">H</div>
          <div><span className="note-kicker">DECISION POLICY</span><strong>Human approval required</strong><p>No automatic claim approval, rejection, or settlement is made by this application.</p></div>
        </div>
        <div className="hero-index" aria-hidden="true">IA / 01</div>
      </section>

      <section className="desk-section workflow-section">
        <div className="section-heading"><div><span className="eyebrow">HOW IT WORKS</span><h2>A reviewable path from photo to report</h2></div><span className="section-aside">M0 — M7 · evidence pipeline</span></div>
        <div className="workflow-grid">
          {STEPS.map(([number, title, description]) => (
            <article className="workflow-card" key={number}>
              <span className="workflow-number">{number}</span>
              <h3>{title}</h3>
              <p>{description}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="desk-section modules-section">
        <div className="section-heading"><div><span className="eyebrow">ANALYSIS STAGES</span><h2>What the pipeline reviews</h2></div><span className="section-aside">Select a stage to inspect it</span></div>
        <div className="module-grid">
          {modules.map((module) => (
            <button className="module-card" key={module.id} onClick={() => onModuleSelect(module.id)}>
              <span className="module-card-top"><span className="module-card-id">{module.id}</span><span className="module-card-arrow" aria-hidden="true">↗</span></span>
              <strong>{module.name}</strong>
              <p>{module.description}</p>
            </button>
          ))}
        </div>
      </section>

      <aside className="privacy-note">
        <span className="privacy-mark" aria-hidden="true">i</span>
        <p><strong>Privacy and evidence handling.</strong> Face and plate redaction has not been validated as a privacy guarantee. Use only images authorized for assessment, and follow the institution’s approved retention and access policy.</p>
      </aside>
    </div>
  )
}
