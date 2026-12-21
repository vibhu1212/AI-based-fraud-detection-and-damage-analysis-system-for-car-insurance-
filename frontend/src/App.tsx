import { useCallback, useEffect, useState } from 'react'
import ModuleTestPanel from './components/ModuleTestPanel'
import PipelineTestMode from './components/PipelineTestMode'
import OverviewDashboard from './components/OverviewDashboard'

type View = 'overview' | 'assessment' | 'module'

interface ModuleInfo {
  id: string
  name: string
  description: string
}

const MODULES: ModuleInfo[] = [
  { id: 'M0', name: 'Image quality & privacy', description: 'Checks image usability and reports detected face or plate redaction signals.' },
  { id: 'M1', name: 'Authenticity review', description: 'Surfaces image-editing and metadata indicators for human review.' },
  { id: 'M2', name: 'Vehicle category', description: 'Predicts a vehicle category and flags uncertain results.' },
  { id: 'M3', name: 'Vehicle parts', description: 'Proposes vehicle-part detections and segmentation masks.' },
  { id: 'M4', name: 'Visible damage', description: 'Proposes visible damage regions and classes for surveyor confirmation.' },
  { id: 'M5', name: 'Depth & geometry', description: 'Estimates depth and geometry with measurement grades and uncertainty.' },
  { id: 'M6', name: 'Repair cost review', description: 'Uses source-linked quote details when available; does not produce a settlement decision.' },
  { id: 'M7', name: 'Assessment draft', description: 'Assembles upstream evidence into a human-reviewed report draft.' },
]

const API_BASE = `${window.location.protocol}//${window.location.hostname}:8000/api`

function App() {
  const [currentView, setCurrentView] = useState<View>('overview')
  const [selectedModule, setSelectedModule] = useState('M0')
  const [backend, setBackend] = useState<'checking' | 'online' | 'offline'>('checking')

  useEffect(() => {
    let live = true
    const check = async () => {
      try {
        const response = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(4000) })
        if (live) setBackend(response.ok ? 'online' : 'offline')
      } catch {
        if (live) setBackend('offline')
      }
    }
    void check()
    const timer = window.setInterval(check, 15000)
    return () => {
      live = false
      window.clearInterval(timer)
    }
  }, [])

  const openModule = useCallback((moduleId: string) => {
    setSelectedModule(moduleId)
    setCurrentView('module')
  }, [])

  const viewTitle = currentView === 'assessment'
    ? 'New assessment'
    : currentView === 'module'
      ? `${selectedModule} module review`
      : 'Assessment desk'

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Main navigation">
        <a className="brand" href="#home" onClick={(event) => { event.preventDefault(); setCurrentView('overview') }}>
          <span className="brand-mark" aria-hidden="true">I</span>
          <span className="brand-copy"><strong>InsurAI</strong><small>Vehicle assessment</small></span>
        </a>

        <div className="nav-label">Workspace</div>
        <nav className="primary-nav">
          <button className={`nav-item ${currentView === 'overview' ? 'active' : ''}`} onClick={() => setCurrentView('overview')} aria-current={currentView === 'overview' ? 'page' : undefined}>
            <span className="nav-glyph" aria-hidden="true">⌂</span> Assessment desk
          </button>
          <button className={`nav-item nav-cta ${currentView === 'assessment' ? 'active' : ''}`} onClick={() => setCurrentView('assessment')} aria-current={currentView === 'assessment' ? 'page' : undefined}>
            <span className="nav-glyph" aria-hidden="true">＋</span> New assessment
          </button>
        </nav>

        <div className="nav-label module-nav-label">Pipeline modules</div>
        <nav className="module-nav" aria-label="Pipeline modules">
          {MODULES.map((module) => (
            <button key={module.id} className={`nav-item module-nav-item ${currentView === 'module' && selectedModule === module.id ? 'active' : ''}`} onClick={() => openModule(module.id)} aria-current={currentView === 'module' && selectedModule === module.id ? 'page' : undefined}>
              <span className="module-code">{module.id}</span><span>{module.name}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <span className={`connection-dot ${backend}`} aria-hidden="true" />
          <span>{backend === 'checking' ? 'Checking service' : backend === 'online' ? 'Analysis service online' : 'Analysis service offline'}</span>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb"><span>Claims workspace</span><span aria-hidden="true">/</span><strong>{viewTitle}</strong></div>
          <div className="review-principle"><span className="principle-dot" /> AI drafts <span aria-hidden="true">·</span> human approves</div>
        </header>
        <div className="content-stage">
          {currentView === 'overview' && <OverviewDashboard modules={MODULES} onModuleSelect={openModule} onStart={() => setCurrentView('assessment')} />}
          {currentView === 'assessment' && <PipelineTestMode />}
          {currentView === 'module' && <ModuleTestPanel module={MODULES.find((module) => module.id === selectedModule)!} />}
        </div>
        <footer className="app-footer">Research prototype · Outputs require authorized surveyor review</footer>
      </main>
    </div>
  )
}

export default App
