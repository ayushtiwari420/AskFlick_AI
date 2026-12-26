import { useEffect, useState } from 'react'
import {
  CheckCircle2,
  Cpu,
  Database,
  MessageSquare,
  SlidersHorizontal,
} from 'lucide-react'
import { PrimaryButton } from '../components/common/Button'
import Card from '../components/common/Card'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'
import { useChatSession } from '../hooks/useChatSession'
import { getSystemHealth } from '../services/systemHealthService'

const SETTINGS_SECTIONS = [
  { id: 'general', label: 'General', icon: SlidersHorizontal },
  { id: 'chat', label: 'Chat Preferences', icon: MessageSquare },
  { id: 'model', label: 'Model Configuration', icon: Cpu },
  { id: 'storage', label: 'Data & Storage', icon: Database },
]

function ToggleSwitch({ id, checked, onChange, label }) {
  return (
    <button
      id={id}
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      onClick={() => onChange(!checked)}
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
        checked
          ? 'border-[var(--color-accent)] bg-[var(--color-accent)]'
          : 'border-[var(--color-border)] bg-[var(--color-elevated)]'
      }`}
    >
      <span
        className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
          checked ? 'translate-x-4' : 'translate-x-0.5'
        }`}
      />
    </button>
  )
}

export default function Settings() {
  const { preferences, updatePreferences } = useChatSession()
  const [activeSection, setActiveSection] = useState('general')
  const [health, setHealth] = useState(null)

  const [workspaceName, setWorkspaceName] = useState('AskFlick')
  const [appearance, setAppearance] = useState('Dark (AskFlick Indigo)')
  const [language, setLanguage] = useState('English')

  const [defaultScope, setDefaultScope] = useState('All documents')
  const [defaultTopK, setDefaultTopK] = useState(() =>
    String(preferences?.defaultTopK ?? 3),
  )
  const [showCitations, setShowCitations] = useState(
    () => preferences?.showCitations ?? true,
  )
  const [enterToSend, setEnterToSend] = useState(
    () => preferences?.enterToSend ?? true,
  )

  const [savedNotice, setSavedNotice] = useState('')

  useEffect(() => {
    let active = true
    getSystemHealth()
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  const handleSave = (event) => {
    event.preventDefault()
    updatePreferences({
      defaultTopK: Number(defaultTopK) || 3,
      showCitations,
      enterToSend,
    })
    setSavedNotice('Chat preferences saved to browser storage.')
    setTimeout(() => setSavedNotice(''), 3500)
  }

  const llmInfo = health?.services?.llm || health?.services?.ollama
  const embInfo = health?.services?.embedding

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        description="Inspect workspace configuration and manage session-level preferences."
      />

      <div className="flex flex-col gap-6 md:flex-row">
        {/* Left-side in-page settings navigation */}
        <nav
          aria-label="Settings sections"
          className="flex gap-1.5 overflow-x-auto pb-1 md:w-56 md:shrink-0 md:flex-col md:overflow-visible md:pb-0"
        >
          {SETTINGS_SECTIONS.map(({ id, label, icon: Icon }) => {
            const isActive = activeSection === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveSection(id)}
                className={`inline-flex shrink-0 items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                  isActive
                    ? 'bg-[var(--color-accent-soft)] font-medium text-[var(--color-ink)] ring-1 ring-inset ring-[var(--color-accent)]/30'
                    : 'text-[var(--color-muted)] hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]'
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isActive
                      ? 'text-[var(--color-accent-secondary)]'
                      : 'text-[var(--color-muted)]'
                  }`}
                  aria-hidden="true"
                />
                <span>{label}</span>
              </button>
            )
          })}
        </nav>

        {/* Main settings content area */}
        <form onSubmit={handleSave} className="min-w-0 flex-1 space-y-4">
          {activeSection === 'general' && (
            <Card as="section">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--color-border)]/80 px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                    General
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                    Basic workspace identity and interface preferences.
                  </p>
                </div>
                <StatusBadge status="planned" label="Session Only" />
              </div>

              <div className="divide-y divide-[var(--color-border)]/70 px-5">
                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="workspace-name"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Workspace name
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Display name for this workspace.
                    </p>
                  </div>
                  <input
                    id="workspace-name"
                    type="text"
                    value={workspaceName}
                    onChange={(e) => setWorkspaceName(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-3 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
                  />
                </div>

                <div className="flex flex-col gap-1 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <p className="text-xs font-medium text-[var(--color-ink)]">
                      Workspace type
                    </p>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Deployment scope of this instance.
                    </p>
                  </div>
                  <span className="text-xs text-[var(--color-muted)]">
                    Local Workspace
                  </span>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="appearance"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Appearance
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Interface color theme.
                    </p>
                  </div>
                  <select
                    id="appearance"
                    value={appearance}
                    onChange={(e) => setAppearance(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-2.5 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
                  >
                    <option
                      value="Dark (AskFlick Indigo)"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      Dark (AskFlick Indigo)
                    </option>
                  </select>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="language"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Interface language
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Primary language for UI labels.
                    </p>
                  </div>
                  <select
                    id="language"
                    value={language}
                    onChange={(e) => setLanguage(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-2.5 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
                  >
                    <option
                      value="English"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      English
                    </option>
                  </select>
                </div>
              </div>
            </Card>
          )}

          {activeSection === 'chat' && (
            <Card as="section">
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--color-border)]/80 px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                    Chat Preferences
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                    Default retrieval and composer behavior for new
                    conversations.
                  </p>
                </div>
                <StatusBadge status="planned" label="Session Only" />
              </div>

              <div className="divide-y divide-[var(--color-border)]/70 px-5">
                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="default-scope"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Default document scope
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Documents queried by default in new chats.
                    </p>
                  </div>
                  <select
                    id="default-scope"
                    value={defaultScope}
                    onChange={(e) => setDefaultScope(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-2.5 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
                  >
                    <option
                      value="All documents"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      All documents
                    </option>
                  </select>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="default-topk"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Default retrieval count
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Number of matching chunks retrieved per query.
                    </p>
                  </div>
                  <select
                    id="default-topk"
                    value={defaultTopK}
                    onChange={(e) => setDefaultTopK(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-2.5 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none sm:w-56"
                  >
                    <option
                      value="1"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      1
                    </option>
                    <option
                      value="3"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      3
                    </option>
                    <option
                      value="5"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      5
                    </option>
                    <option
                      value="10"
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      10
                    </option>
                  </select>
                </div>

                <div className="flex items-center justify-between gap-4 py-4">
                  <div>
                    <label
                      htmlFor="show-citations"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Show source citations
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Display retrieved document references below answers.
                    </p>
                  </div>
                  <ToggleSwitch
                    id="show-citations"
                    checked={showCitations}
                    onChange={setShowCitations}
                    label="Show source citations"
                  />
                </div>

                <div className="flex items-center justify-between gap-4 py-4">
                  <div>
                    <label
                      htmlFor="enter-to-send"
                      className="text-xs font-medium text-[var(--color-ink)]"
                    >
                      Enter to send message
                    </label>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      Press Enter to submit, Shift + Enter for a new line.
                    </p>
                  </div>
                  <ToggleSwitch
                    id="enter-to-send"
                    checked={enterToSend}
                    onChange={setEnterToSend}
                    label="Enter to send message"
                  />
                </div>
              </div>
            </Card>
          )}

          {activeSection === 'model' && (
            <Card as="section">
              <div className="flex items-start justify-between gap-3 border-b border-[var(--color-border)]/80 px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                    Model Configuration
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                    Read-only view of the active backend inference setup.
                  </p>
                </div>
                <StatusBadge status="planned" label="Read-only" />
              </div>

              <dl className="divide-y divide-[var(--color-border)]/70 px-5 text-xs">
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">LLM provider</dt>
                  <dd className="font-medium text-[var(--color-ink)]">
                    {llmInfo?.provider || 'Loading...'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">LLM model</dt>
                  <dd className="font-mono font-medium text-[var(--color-ink)]">
                    {llmInfo?.model || '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Embedding provider</dt>
                  <dd className="font-medium text-[var(--color-ink)]">
                    {embInfo?.provider || 'Loading...'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Embedding model</dt>
                  <dd className="font-mono font-medium text-[var(--color-accent-secondary)]">
                    {embInfo?.model || '—'}
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Environment</dt>
                  <dd className="font-medium text-[var(--color-ink)]">
                    {health?.environment || 'development'}
                  </dd>
                </div>
              </dl>
            </Card>
          )}

          {activeSection === 'storage' && (
            <Card as="section">
              <div className="flex items-start justify-between gap-3 border-b border-[var(--color-border)]/80 px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                    Data &amp; Storage
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                    Storage architecture used by the RAG pipeline.
                  </p>
                </div>
                <StatusBadge status="planned" label="Read-only" />
              </div>

              <dl className="divide-y divide-[var(--color-border)]/70 px-5 text-xs">
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Storage mode</dt>
                  <dd className="font-medium text-[var(--color-ink)]">Local</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Document format</dt>
                  <dd className="font-medium text-[var(--color-ink)]">PDF</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">
                    Maximum upload size
                  </dt>
                  <dd className="font-mono font-medium text-[var(--color-ink)]">
                    10 MB
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">Vector database</dt>
                  <dd className="font-medium text-[var(--color-ink)]">
                    ChromaDB
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[var(--color-muted)]">
                    Metadata database
                  </dt>
                  <dd className="font-medium text-[var(--color-ink)]">
                    SQLite
                  </dd>
                </div>
              </dl>
            </Card>
          )}

          {/* Save bar for editable preference sections */}
          {(activeSection === 'general' || activeSection === 'chat') && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="min-h-[20px] text-xs">
                {savedNotice && (
                  <span className="inline-flex items-center gap-1.5 text-[var(--color-success-ink)]">
                    <CheckCircle2
                      className="h-3.5 w-3.5 shrink-0"
                      aria-hidden="true"
                    />
                    <span>{savedNotice}</span>
                  </span>
                )}
              </div>
              <PrimaryButton type="submit" size="md">
                Save Preferences
              </PrimaryButton>
            </div>
          )}
        </form>
      </div>
    </div>
  )
}
