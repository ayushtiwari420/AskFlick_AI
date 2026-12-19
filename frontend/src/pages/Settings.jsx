import { useState } from 'react'
import {
  CheckCircle2,
  Cpu,
  Database,
  MessageSquare,
  SlidersHorizontal,
} from 'lucide-react'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'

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
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] ${
        checked
          ? 'border-[#E87936] bg-[#E87936]'
          : 'border-[#E9E6DF] bg-[#F0EEE9]'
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
  const [activeSection, setActiveSection] = useState('general')

  // Local frontend-only preferences state
  const [workspaceName, setWorkspaceName] = useState('Nexus AI')
  const [appearance, setAppearance] = useState('Light')
  const [language, setLanguage] = useState('English')

  const [defaultScope, setDefaultScope] = useState('All documents')
  const [defaultTopK, setDefaultTopK] = useState('3')
  const [showCitations, setShowCitations] = useState(true)
  const [enterToSend, setEnterToSend] = useState(true)

  const [savedNotice, setSavedNotice] = useState('')

  const handleSave = (event) => {
    event.preventDefault()
    setSavedNotice(
      'Preferences updated in local session state (not persisted across browser refresh).',
    )
    setTimeout(() => setSavedNotice(''), 3500)
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        description="Configure your workspace and manage application preferences."
      />

      <div className="flex flex-col gap-6 md:flex-row">
        {/* Left-side in-page settings navigation */}
        <nav
          aria-label="Settings sections"
          className="flex gap-1 overflow-x-auto pb-1 md:w-52 md:shrink-0 md:flex-col md:overflow-visible md:pb-0"
        >
          {SETTINGS_SECTIONS.map(({ id, label, icon: Icon }) => {
            const isActive = activeSection === id
            return (
              <button
                key={id}
                type="button"
                onClick={() => setActiveSection(id)}
                className={`inline-flex shrink-0 items-center gap-2.5 rounded-md px-3 py-2 text-left text-xs transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] ${
                  isActive
                    ? 'bg-[#FCEBDD] font-medium text-[#24231F]'
                    : 'text-[#858078] hover:bg-[#F0EEE9] hover:text-[#24231F]'
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isActive ? 'text-[#E87936]' : 'text-[#858078]'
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
            <section className="rounded-lg border border-[#E9E6DF] bg-white">
              <div className="border-b border-[#E9E6DF] px-5 py-4">
                <h2 className="text-sm font-semibold text-[#24231F]">General</h2>
                <p className="mt-0.5 text-xs text-[#858078]">
                  Basic workspace identity and interface preferences.
                </p>
              </div>

              <div className="divide-y divide-[#E9E6DF] px-5">
                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="workspace-name"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Workspace name
                    </label>
                    <p className="text-[11px] text-[#858078]">
                      Display name for this workspace.
                    </p>
                  </div>
                  <input
                    id="workspace-name"
                    type="text"
                    value={workspaceName}
                    onChange={(e) => setWorkspaceName(e.target.value)}
                    className="h-8 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 text-xs text-[#24231F] focus:border-[#E87936] focus:bg-white focus:outline-none sm:w-56"
                  />
                </div>

                <div className="flex flex-col gap-1 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <p className="text-xs font-medium text-[#24231F]">
                      Workspace type
                    </p>
                    <p className="text-[11px] text-[#858078]">
                      Deployment scope of this instance.
                    </p>
                  </div>
                  <span className="text-xs text-[#858078]">
                    Local Workspace
                  </span>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="appearance"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Appearance
                    </label>
                    <p className="text-[11px] text-[#858078]">
                      Interface color theme.
                    </p>
                  </div>
                  <select
                    id="appearance"
                    value={appearance}
                    onChange={(e) => setAppearance(e.target.value)}
                    className="h-8 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2.5 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none sm:w-56"
                  >
                    <option value="Light">Light</option>
                  </select>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="language"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Interface language
                    </label>
                    <p className="text-[11px] text-[#858078]">
                      Primary language for UI labels.
                    </p>
                  </div>
                  <select
                    id="language"
                    value={language}
                    onChange={(e) => setLanguage(e.target.value)}
                    className="h-8 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2.5 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none sm:w-56"
                  >
                    <option value="English">English</option>
                  </select>
                </div>
              </div>
            </section>
          )}

          {activeSection === 'chat' && (
            <section className="rounded-lg border border-[#E9E6DF] bg-white">
              <div className="border-b border-[#E9E6DF] px-5 py-4">
                <h2 className="text-sm font-semibold text-[#24231F]">
                  Chat Preferences
                </h2>
                <p className="mt-0.5 text-xs text-[#858078]">
                  Default retrieval and composer behavior for new conversations.
                </p>
              </div>

              <div className="divide-y divide-[#E9E6DF] px-5">
                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="default-scope"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Default document scope
                    </label>
                    <p className="text-[11px] text-[#858078]">
                      Documents queried by default in new chats.
                    </p>
                  </div>
                  <select
                    id="default-scope"
                    value={defaultScope}
                    onChange={(e) => setDefaultScope(e.target.value)}
                    className="h-8 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2.5 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none sm:w-56"
                  >
                    <option value="All documents">All documents</option>
                  </select>
                </div>

                <div className="flex flex-col gap-2 py-4 sm:flex-row sm:items-center sm:justify-between">
                  <div>
                    <label
                      htmlFor="default-topk"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Default retrieval count
                    </label>
                    <p className="text-[11px] text-[#858078]">
                      Number of matching chunks retrieved per query.
                    </p>
                  </div>
                  <select
                    id="default-topk"
                    value={defaultTopK}
                    onChange={(e) => setDefaultTopK(e.target.value)}
                    className="h-8 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-2.5 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none sm:w-56"
                  >
                    <option value="1">1</option>
                    <option value="3">3</option>
                    <option value="5">5</option>
                    <option value="10">10</option>
                  </select>
                </div>

                <div className="flex items-center justify-between gap-4 py-4">
                  <div>
                    <label
                      htmlFor="show-citations"
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Show source citations
                    </label>
                    <p className="text-[11px] text-[#858078]">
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
                      className="text-xs font-medium text-[#24231F]"
                    >
                      Enter to send message
                    </label>
                    <p className="text-[11px] text-[#858078]">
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
            </section>
          )}

          {activeSection === 'model' && (
            <section className="rounded-lg border border-[#E9E6DF] bg-white">
              <div className="flex items-start justify-between gap-3 border-b border-[#E9E6DF] px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[#24231F]">
                    Model Configuration
                  </h2>
                  <p className="mt-0.5 text-xs text-[#858078]">
                    Read-only view of the active backend inference setup.
                  </p>
                </div>
                <StatusBadge status="planned" label="Read-only" />
              </div>

              <dl className="divide-y divide-[#E9E6DF] px-5 text-xs">
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Current provider</dt>
                  <dd className="font-medium text-[#24231F]">Ollama</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Current model</dt>
                  <dd className="font-medium text-[#24231F]">Qwen 3 (4B)</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Embedding model</dt>
                  <dd className="font-mono font-medium text-[#24231F]">
                    nomic-embed-text
                  </dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Runtime</dt>
                  <dd className="font-medium text-[#24231F]">Local</dd>
                </div>
              </dl>
            </section>
          )}

          {activeSection === 'storage' && (
            <section className="rounded-lg border border-[#E9E6DF] bg-white">
              <div className="flex items-start justify-between gap-3 border-b border-[#E9E6DF] px-5 py-4">
                <div>
                  <h2 className="text-sm font-semibold text-[#24231F]">
                    Data &amp; Storage
                  </h2>
                  <p className="mt-0.5 text-xs text-[#858078]">
                    Storage architecture used by the RAG pipeline.
                  </p>
                </div>
                <StatusBadge status="planned" label="Read-only" />
              </div>

              <dl className="divide-y divide-[#E9E6DF] px-5 text-xs">
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Storage mode</dt>
                  <dd className="font-medium text-[#24231F]">Local</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Document format</dt>
                  <dd className="font-medium text-[#24231F]">PDF</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Maximum upload size</dt>
                  <dd className="font-medium text-[#24231F]">10 MB</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Vector database</dt>
                  <dd className="font-medium text-[#24231F]">ChromaDB</dd>
                </div>
                <div className="flex items-center justify-between py-3.5">
                  <dt className="text-[#858078]">Metadata database</dt>
                  <dd className="font-medium text-[#24231F]">SQLite</dd>
                </div>
              </dl>
            </section>
          )}

          {/* Save bar for editable preference sections */}
          {(activeSection === 'general' || activeSection === 'chat') && (
            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <div className="min-h-[20px] text-xs text-[#24231F]">
                {savedNotice && (
                  <span className="inline-flex items-center gap-1.5 text-emerald-700">
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                    <span>{savedNotice}</span>
                  </span>
                )}
              </div>
              <button
                type="submit"
                className="inline-flex items-center rounded-md bg-[#E87936] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
              >
                Save Preferences
              </button>
            </div>
          )}
        </form>
      </div>
    </div>
  )
}
