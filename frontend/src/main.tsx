import { Component, StrictMode, type ErrorInfo, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

class AppErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('InsurAI interface rendering failed', error, info.componentStack)
  }

  render() {
    if (this.state.failed) {
      return (
        <main role="alert" style={{ maxWidth: 720, margin: '12vh auto', padding: 24, fontFamily: 'system-ui, sans-serif' }}>
          <h1>The assessment screen could not display this result</h1>
          <p>Reload the application and try again. If the issue repeats, check the backend log and share the browser console error with the project maintainer.</p>
          <button type="button" onClick={() => window.location.reload()}>Reload InsurAI</button>
        </main>
      )
    }
    return this.props.children
  }
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <AppErrorBoundary>
      <App />
    </AppErrorBoundary>
  </StrictMode>,
)
