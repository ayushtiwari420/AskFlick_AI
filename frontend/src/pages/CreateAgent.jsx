import { useEffect, useRef, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { ArrowLeft, Check, History, Loader2, Save } from 'lucide-react'
import ErrorBanner from '../components/common/ErrorBanner'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'
import { useChatSession } from '../hooks/useChatSession'
import {
  createAgent,
  getAgent,
  listAgentVersions,
  listApprovedModels,
  listAvailableTools,
  updateAgent,
} from '../services/agentService'
import { listDocuments } from '../services/documentService'

const RETRIEVAL_STRATEGIES = [
  { value: 'auto', label: 'Auto (Adaptive Router)' },
  { value: 'hybrid', label: 'Hybrid (BM25 + Dense RRF)' },
  { value: 'dense', label: 'Dense Vector Only' },
  { value: 'lexical', label: 'BM25 Lexical Only' },
]

const INPUT_CLASS =
  'mt-1.5 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)] px-3 py-2 text-xs text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/60 focus:border-[var(--color-accent)] focus:outline-none'

export default function CreateAgent() {
  const { agentId } = useParams()
  const isEditMode = Boolean(agentId)
  const navigate = useNavigate()
  const { refreshAgents } = useChatSession()
  const submittingRef = useRef(false)

  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [successMsg, setSuccessMsg] = useState('')

  // Catalogs from backend
  const [models, setModels] = useState([])
  const [tools, setTools] = useState([])
  const [documents, setDocuments] = useState([])
  const [versions, setVersions] = useState([])

  // Form fields
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [systemInstructions, setSystemInstructions] = useState(
    'You are a helpful AskFlick enterprise assistant. Answer accurately using only authorized tools and retrieved document evidence.',
  )
  const [modelName, setModelName] = useState('nvidia/nemotron-3.5-super-vl:free')
  const [temperature, setTemperature] = useState(0.0)
  const [allowedTools, setAllowedTools] = useState([
    'search_documents_tool',
    'add',
    'subtract',
    'multiply',
    'divide',
  ])
  const [documentScopeMode, setDocumentScopeMode] = useState('all')
  const [allowedDocumentIds, setAllowedDocumentIds] = useState([])
  const [memoryEnabled, setMemoryEnabled] = useState(true)
  const [retrievalStrategy, setRetrievalStrategy] = useState('auto')
  const [retrievalTopK, setRetrievalTopK] = useState(3)
  const [maxIterations, setMaxIterations] = useState(6)
  const [maxToolCalls, setMaxToolCalls] = useState(8)
  const [changeNote, setChangeNote] = useState('')
  const [currentVersion, setCurrentVersion] = useState(1)

  useEffect(() => {
    let active = true
    async function loadInitial() {
      setLoading(true)
      setError('')
      try {
        const [modelsData, toolsData, docsData] = await Promise.all([
          listApprovedModels(),
          listAvailableTools(),
          listDocuments().catch(() => ({ documents: [] })),
        ])
        if (!active) return

        const approvedModels = modelsData.models || []
        setModels(approvedModels)
        setTools(toolsData.tools || [])
        setDocuments((docsData.documents || []).filter((d) => d.status === 'indexed'))

        if (isEditMode && agentId) {
          const [agentData, versionsData] = await Promise.all([
            getAgent(agentId),
            listAgentVersions(agentId).catch(() => ({ versions: [] })),
          ])
          if (!active) return
          setName(agentData.name || '')
          setDescription(agentData.description || '')
          setSystemInstructions(agentData.system_instructions || '')
          setModelName(agentData.model_name || approvedModels[0]?.id || '')
          setTemperature(agentData.temperature ?? 0.0)
          setAllowedTools(agentData.allowed_tools || [])
          setDocumentScopeMode(agentData.document_scope_mode || 'all')
          setAllowedDocumentIds(agentData.allowed_document_ids || [])
          setMemoryEnabled(Boolean(agentData.memory_enabled))
          setRetrievalStrategy(agentData.retrieval_strategy || 'auto')
          setRetrievalTopK(agentData.retrieval_top_k ?? 3)
          setMaxIterations(agentData.max_iterations ?? 6)
          setMaxToolCalls(agentData.max_tool_calls ?? 8)
          setCurrentVersion(agentData.current_version ?? 1)
          setVersions(versionsData.versions || [])
        } else if (approvedModels.length > 0) {
          setModelName(approvedModels[0].id)
        }
      } catch (err) {
        if (active) setError(err.message || 'Failed to load agent builder data.')
      } finally {
        if (active) setLoading(false)
      }
    }
    loadInitial()
    return () => {
      active = false
    }
  }, [agentId, isEditMode])

  const toggleTool = (toolName) => {
    setAllowedTools((prev) =>
      prev.includes(toolName)
        ? prev.filter((t) => t !== toolName)
        : [...prev, toolName],
    )
  }

  const toggleDocument = (docId) => {
    setAllowedDocumentIds((prev) =>
      prev.includes(docId)
        ? prev.filter((id) => id !== docId)
        : [...prev, docId],
    )
  }

  const handleSubmit = async (event) => {
    event.preventDefault()
    if (saving || submittingRef.current) return

    if (!name.trim()) {
      setError('Agent name is required.')
      return
    }
    if (!systemInstructions.trim()) {
      setError('System instructions are required.')
      return
    }

    submittingRef.current = true
    setSaving(true)
    setError('')
    setSuccessMsg('')

    const payload = {
      name: name.trim(),
      description: description.trim(),
      system_instructions: systemInstructions.trim(),
      model_name: modelName,
      temperature: Number(temperature),
      allowed_tools: allowedTools,
      document_scope_mode: documentScopeMode,
      allowed_document_ids:
        documentScopeMode === 'selected' ? allowedDocumentIds : [],
      memory_enabled: memoryEnabled,
      retrieval_strategy: retrievalStrategy,
      retrieval_top_k: Number(retrievalTopK),
      max_iterations: Number(maxIterations),
      max_tool_calls: Number(maxToolCalls),
    }

    try {
      if (isEditMode && agentId) {
        if (changeNote.trim()) {
          payload.change_note = changeNote.trim()
        }
        const updated = await updateAgent(agentId, payload)
        setCurrentVersion(updated.current_version)
        setChangeNote('')
        setSuccessMsg(`Saved configuration revision v${updated.current_version}.`)
        await refreshAgents().catch(() => {})
        const versionsData = await listAgentVersions(agentId).catch(() => ({
          versions: [],
        }))
        setVersions(versionsData.versions || [])
      } else {
        const created = await createAgent(payload)
        await refreshAgents().catch(() => {})
        navigate('/agents', {
          replace: true,
          state: { createdAgentName: created.name },
        })
      }
    } catch (err) {
      setError(err.message || 'Failed to save agent configuration.')
    } finally {
      submittingRef.current = false
      setSaving(false)
    }
  }

  if (loading) {
    return (
      <div className="flex items-center justify-center rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] py-16 text-xs text-[var(--color-muted)]">
        <Loader2
          className="mr-2 h-4 w-4 animate-spin text-[var(--color-accent-secondary)]"
          aria-hidden="true"
        />
        <span>Loading agent builder...</span>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title={isEditMode ? `Edit Agent · v${currentVersion}` : 'Create Custom Agent'}
        description="Configure instructions, approved model, server-enforced tools, document scope, and retrieval behavior."
        actions={
          <button
            type="button"
            onClick={() => navigate('/agents')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1.5 text-xs font-medium text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]/50 hover:bg-[var(--color-elevated)]"
          >
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Back to Agents</span>
          </button>
        }
      />

      {error && <ErrorBanner title="Validation or save error" message={error} />}

      {successMsg && (
        <div className="flex items-center gap-2 rounded-xl border border-[var(--color-success)]/35 bg-[var(--color-success-soft)] px-4 py-3 text-xs text-[var(--color-success-ink)]">
          <Check className="h-4 w-4 shrink-0" aria-hidden="true" />
          <span>{successMsg}</span>
        </div>
      )}

      <form onSubmit={handleSubmit} className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Main configuration column */}
        <div className="space-y-6 lg:col-span-2">
          {/* Identity & Instructions */}
          <section className="space-y-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6">
            <h2 className="text-sm font-semibold text-[var(--color-ink)]">
              Identity &amp; System Instructions
            </h2>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Agent name
                </label>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g., Security Compliance Analyst"
                  className={`${INPUT_CLASS} text-sm`}
                />
              </div>
              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Description
                </label>
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Short summary of the agent's role"
                  className={`${INPUT_CLASS} text-sm`}
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--color-ink)]">
                System instructions
              </label>
              <textarea
                rows={5}
                value={systemInstructions}
                onChange={(e) => setSystemInstructions(e.target.value)}
                className={`${INPUT_CLASS} p-3 leading-relaxed`}
              />
              <p className="mt-1.5 text-[11px] text-[var(--color-muted)]">
                Platform security directives (untrusted-data isolation &amp; scope enforcement) are always appended by the server.
              </p>
            </div>
          </section>

          {/* Model & Execution Limits */}
          <section className="space-y-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6">
            <h2 className="text-sm font-semibold text-[var(--color-ink)]">
              Model &amp; Execution Limits
            </h2>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Approved model
                </label>
                <select
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className={INPUT_CLASS}
                >
                  {models.map((m) => (
                    <option
                      key={m.id}
                      value={m.id}
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Temperature ({temperature})
                </label>
                <input
                  type="range"
                  min="0"
                  max="1.5"
                  step="0.1"
                  value={temperature}
                  onChange={(e) => setTemperature(parseFloat(e.target.value))}
                  className="mt-3 w-full accent-[var(--color-accent)]"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Max iterations
                </label>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={maxIterations}
                  onChange={(e) => setMaxIterations(Number(e.target.value))}
                  className={INPUT_CLASS}
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Max tool calls
                </label>
                <input
                  type="number"
                  min={1}
                  max={30}
                  value={maxToolCalls}
                  onChange={(e) => setMaxToolCalls(Number(e.target.value))}
                  className={INPUT_CLASS}
                />
              </div>
            </div>

            <label className="flex cursor-pointer items-center gap-2 pt-1 text-xs text-[var(--color-ink)]">
              <input
                type="checkbox"
                checked={memoryEnabled}
                onChange={(e) => setMemoryEnabled(e.target.checked)}
                className="rounded border-[var(--color-border)] accent-[var(--color-accent)]"
              />
              <span>
                Enable persistent conversation memory (LangGraph SQLite checkpointing)
              </span>
            </label>
          </section>

          {/* Tools */}
          <section className="space-y-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                Permitted Tools
              </h2>
              <span className="text-xs text-[var(--color-muted)]">
                {allowedTools.length} selected
              </span>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {tools.map((tool) => {
                const checked = allowedTools.includes(tool.name)
                return (
                  <label
                    key={tool.name}
                    className={`flex cursor-pointer items-start gap-2.5 rounded-lg border p-3 text-xs transition-colors ${
                      checked
                        ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)]'
                        : 'border-[var(--color-border)] bg-[var(--color-canvas)] hover:border-[var(--color-accent)]/40'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleTool(tool.name)}
                      className="mt-0.5 rounded border-[var(--color-border)] accent-[var(--color-accent)]"
                    />
                    <div>
                      <div className="font-medium text-[var(--color-ink)]">
                        {tool.label}
                      </div>
                      <div className="text-[11px] text-[var(--color-muted)]">
                        {tool.description}
                      </div>
                    </div>
                  </label>
                )
              })}
            </div>
          </section>

          {/* Document Scope & Retrieval */}
          <section className="space-y-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6">
            <h2 className="text-sm font-semibold text-[var(--color-ink)]">
              Document Scope &amp; Advanced Retrieval
            </h2>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Document scope
                </label>
                <select
                  value={documentScopeMode}
                  onChange={(e) => setDocumentScopeMode(e.target.value)}
                  className={INPUT_CLASS}
                >
                  <option value="all">All indexed documents</option>
                  <option value="selected">Selected documents only</option>
                  <option value="none">No documents (pure chat/tools)</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Retrieval strategy
                </label>
                <select
                  value={retrievalStrategy}
                  onChange={(e) => setRetrievalStrategy(e.target.value)}
                  className={INPUT_CLASS}
                >
                  {RETRIEVAL_STRATEGIES.map((s) => (
                    <option key={s.value} value={s.value}>
                      {s.label}
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Retrieval Top-K
                </label>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={retrievalTopK}
                  onChange={(e) => setRetrievalTopK(Number(e.target.value))}
                  className={INPUT_CLASS}
                />
              </div>
            </div>

            {documentScopeMode === 'selected' && (
              <div className="space-y-2 rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)] p-3">
                <div className="text-xs font-medium text-[var(--color-ink)]">
                  Authorized Documents ({allowedDocumentIds.length} selected)
                </div>
                {documents.length === 0 ? (
                  <p className="text-xs text-[var(--color-muted)]">
                    No indexed documents found. Upload PDFs on the Documents page.
                  </p>
                ) : (
                  <div className="max-h-48 space-y-1.5 overflow-y-auto">
                    {documents.map((doc) => (
                      <label
                        key={doc.document_id}
                        className="flex cursor-pointer items-center gap-2 text-xs text-[var(--color-ink)]"
                      >
                        <input
                          type="checkbox"
                          checked={allowedDocumentIds.includes(doc.document_id)}
                          onChange={() => toggleDocument(doc.document_id)}
                          className="rounded border-[var(--color-border)] accent-[var(--color-accent)]"
                        />
                        <span className="truncate">{doc.filename}</span>
                        <span className="text-[10px] text-[var(--color-muted)]">
                          ({doc.total_chunks} chunks)
                        </span>
                      </label>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>

        {/* Summary & Actions Sidebar */}
        <div className="space-y-5">
          <section className="space-y-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                Configuration Summary
              </h2>
              <StatusBadge
                status="indexed"
                label={isEditMode ? `v${currentVersion}` : 'New'}
              />
            </div>

            <dl className="space-y-2 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-[var(--color-muted)]">Model</dt>
                <dd className="truncate font-medium text-[var(--color-ink)]">
                  {modelName}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[var(--color-muted)]">Tools</dt>
                <dd className="font-medium text-[var(--color-ink)]">
                  {allowedTools.length}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[var(--color-muted)]">Scope</dt>
                <dd className="font-medium text-[var(--color-ink)]">
                  {documentScopeMode}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[var(--color-muted)]">Retrieval</dt>
                <dd className="font-medium text-[var(--color-ink)]">
                  {retrievalStrategy} (top {retrievalTopK})
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-[var(--color-muted)]">Memory</dt>
                <dd className="font-medium text-[var(--color-ink)]">
                  {memoryEnabled ? 'Enabled' : 'Stateless'}
                </dd>
              </div>
            </dl>

            {isEditMode && (
              <div>
                <label className="block text-xs font-medium text-[var(--color-ink)]">
                  Revision note (optional)
                </label>
                <input
                  type="text"
                  value={changeNote}
                  onChange={(e) => setChangeNote(e.target.value)}
                  placeholder="e.g., Restricted to HR docs"
                  className={INPUT_CLASS}
                />
              </div>
            )}

            <button
              type="submit"
              disabled={saving}
              className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-[var(--color-accent)] px-4 py-2 text-xs font-medium text-white shadow-sm shadow-[var(--color-accent)]/25 transition-colors hover:bg-[var(--color-accent-hover)] disabled:opacity-50"
            >
              {saving ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              ) : (
                <Save className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              <span>
                {saving
                  ? 'Saving...'
                  : isEditMode
                    ? 'Save New Revision'
                    : 'Create Agent'}
              </span>
            </button>

            {isEditMode && agentId && (
              <button
                type="button"
                onClick={() => navigate(`/?agentId=${encodeURIComponent(agentId)}`)}
                className="inline-flex w-full items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-elevated)] px-4 py-2 text-xs font-medium text-[var(--color-ink)] transition-colors hover:border-[var(--color-accent)]/50"
              >
                Chat with this Agent
              </button>
            )}
          </section>

          {isEditMode && versions.length > 0 && (
            <section className="space-y-3 rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[var(--color-ink)]">
                <History
                  className="h-3.5 w-3.5 text-[var(--color-accent-secondary)]"
                  aria-hidden="true"
                />
                <span>Revision History</span>
              </div>
              <ul className="max-h-56 space-y-2 overflow-y-auto text-xs">
                {versions.map((v) => (
                  <li
                    key={v.version}
                    className="rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)] p-2.5"
                  >
                    <div className="flex items-center justify-between font-medium text-[var(--color-ink)]">
                      <span>v{v.version}</span>
                      <span className="text-[10px] text-[var(--color-muted)]">
                        {v.created_at?.slice(0, 10)}
                      </span>
                    </div>
                    {v.change_note && (
                      <p className="mt-1 text-[11px] text-[var(--color-muted)]">
                        {v.change_note}
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </form>
    </div>
  )
}
