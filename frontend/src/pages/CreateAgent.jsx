import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, Check, Info, Send } from 'lucide-react'
import MessageBubble from '../components/chat/MessageBubble'
import { PrimaryButton, SecondaryButton } from '../components/common/Button'
import Card from '../components/common/Card'
import {
  FormInput,
  FormSelect,
  FormTextarea,
} from '../components/common/FormInput'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'
import DocumentTable from '../components/documents/DocumentTable'
import FileUploader from '../components/documents/FileUploader'
import { sendChatMessage } from '../services/chatService'
import { listDocuments } from '../services/documentService'

const STEPS = [
  { id: 1, title: 'Basic Info' },
  { id: 2, title: 'Knowledge' },
  { id: 3, title: 'Model' },
  { id: 4, title: 'Retrieval' },
  { id: 5, title: 'Test Agent' },
  { id: 6, title: 'Review' },
]

export default function CreateAgent() {
  const [step, setStep] = useState(1)

  // Step 1: Basic Info (UI scaffolding — not yet persisted by backend)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [systemInstructions, setSystemInstructions] = useState('')
  const [touchedName, setTouchedName] = useState(false)

  // Step 2: Knowledge (live backend documents)
  const [documents, setDocuments] = useState([])
  const [selectedDocumentId, setSelectedDocumentId] = useState('')

  // Step 3 & 4: Model & Retrieval
  const [temperature, setTemperature] = useState(0.2)
  const [topK, setTopK] = useState(3)
  const [chunkSize, setChunkSize] = useState(1000)
  const [chunkOverlap, setChunkOverlap] = useState(200)

  // Step 5: Test Agent (live POST /chat/)
  const [testQuery, setTestQuery] = useState('')
  const [testMessages, setTestMessages] = useState([])
  const [isTesting, setIsTesting] = useState(false)

  useEffect(() => {
    let active = true
    listDocuments()
      .then((data) => {
        if (active) setDocuments(data.documents || [])
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  const reloadDocuments = async () => {
    try {
      const data = await listDocuments()
      setDocuments(data.documents || [])
    } catch {
      // Ignore if backend unreachable
    }
  }

  const handleTestSend = async (event) => {
    event.preventDefault()
    const trimmed = testQuery.trim()
    if (!trimmed || isTesting) return

    const userMsg = { id: crypto.randomUUID(), role: 'user', content: trimmed }
    const assistantId = crypto.randomUUID()
    const loadingMsg = {
      id: assistantId,
      role: 'assistant',
      status: 'loading',
      content: '',
      sources: [],
    }

    setTestMessages((prev) => [...prev, userMsg, loadingMsg])
    setTestQuery('')
    setIsTesting(true)

    try {
      const res = await sendChatMessage({
        query: trimmed,
        top_k: topK,
        document_id: selectedDocumentId || null,
      })
      setTestMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                status: 'complete',
                content: res.answer,
                sources: res.sources || [],
              }
            : m,
        ),
      )
    } catch (err) {
      setTestMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                status: 'error',
                error: err.message || 'Failed to test agent.',
              }
            : m,
        ),
      )
    } finally {
      setIsTesting(false)
    }
  }

  const selectedDoc = documents.find(
    (d) => d.document_id === selectedDocumentId,
  )
  const nameWarning =
    touchedName && !name.trim()
      ? 'Recommended: provide a descriptive name for your agent draft.'
      : ''

  return (
    <div className="space-y-6">
      <PageHeader
        title="Create Agent"
        description="Configure an organization-specific AI assistant and test live RAG retrieval against your documents."
      />

      {/* Stepper */}
      <nav aria-label="Agent creation steps" className="overflow-x-auto pb-1">
        <ol className="flex min-w-max items-center gap-2">
          {STEPS.map((s) => {
            const isCurrent = s.id === step
            const isDone = s.id < step
            return (
              <li key={s.id}>
                <button
                  type="button"
                  onClick={() => setStep(s.id)}
                  aria-current={isCurrent ? 'step' : undefined}
                  className={`inline-flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition-all focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)] ${
                    isCurrent
                      ? 'border-[var(--color-accent)] bg-[var(--color-accent-soft)] text-[var(--color-ink)] shadow-sm shadow-[var(--color-accent)]/15'
                      : isDone
                        ? 'border-[var(--color-border)] bg-[var(--color-surface)] text-[var(--color-ink)] hover:border-[var(--color-accent)]/40'
                        : 'border-[var(--color-border)]/70 bg-[var(--color-canvas)]/60 text-[var(--color-muted)] hover:border-[var(--color-border)] hover:text-[var(--color-ink)]'
                  }`}
                >
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-semibold ${
                      isCurrent
                        ? 'bg-[var(--color-accent)] text-white'
                        : isDone
                          ? 'bg-[var(--color-success)] text-white'
                          : 'bg-[var(--color-elevated)] text-[var(--color-muted)]'
                    }`}
                  >
                    {isDone ? <Check className="h-3 w-3" /> : s.id}
                  </span>
                  <span>{s.title}</span>
                </button>
              </li>
            )
          })}
        </ol>
      </nav>

      {/* Step Content */}
      <Card className="p-6">
        {step === 1 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                  Basic Information
                </h2>
                <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                  Define the identity and intended behavior of this assistant.
                </p>
              </div>
              <StatusBadge status="planned" label="Draft · Local Only" />
            </div>

            <div className="space-y-4">
              <FormInput
                id="agent-name"
                label="Agent name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                onBlur={() => setTouchedName(true)}
                placeholder="e.g., HR Policy Assistant"
                hint={nameWarning}
              />

              <FormInput
                id="agent-description"
                label="Description"
                type="text"
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                placeholder="Answers employee questions from company policy PDFs."
              />

              <FormTextarea
                id="agent-instructions"
                label="System instructions"
                rows={4}
                value={systemInstructions}
                onChange={(e) => setSystemInstructions(e.target.value)}
                placeholder="You are an internal company assistant. Answer concisely and cite the exact policy document..."
                hint="Custom per-agent system prompts are planned; the backend currently uses a unified RAG prompt."
              />
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                  Knowledge Configuration
                </h2>
                <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                  Upload PDFs to the backend vector store or scope testing to a
                  specific document.
                </p>
              </div>
              <StatusBadge status="active" label="Live Backend" />
            </div>

            <FileUploader onUploadComplete={reloadDocuments} />

            {documents.length > 0 && (
              <div className="space-y-4">
                <div className="max-w-md">
                  <FormSelect
                    id="agent-doc-scope"
                    label="Scope test queries to document"
                    value={selectedDocumentId}
                    onChange={(e) => setSelectedDocumentId(e.target.value)}
                  >
                    <option
                      value=""
                      className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                    >
                      All indexed documents
                    </option>
                    {documents
                      .filter((d) => d.status === 'indexed')
                      .map((doc) => (
                        <option
                          key={doc.document_id}
                          value={doc.document_id}
                          className="bg-[var(--color-surface)] text-[var(--color-ink)]"
                        >
                          {doc.filename}
                        </option>
                      ))}
                  </FormSelect>
                </div>

                <DocumentTable documents={documents} />
              </div>
            )}
          </div>
        )}

        {step === 3 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                  Model Configuration
                </h2>
                <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                  Inspect the active local model and planned generation
                  parameters.
                </p>
              </div>
              <StatusBadge status="active" label="Ollama · qwen3:4b" />
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/60 p-4">
                <p className="text-xs font-medium text-[var(--color-muted)]">
                  Active Language Model
                </p>
                <p className="mt-1.5 font-mono text-sm font-semibold text-[var(--color-ink)]">
                  qwen3:4b
                </p>
                <p className="mt-1 text-xs text-[var(--color-muted)]">
                  Provided by local Ollama runtime.
                </p>
              </div>

              <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/60 p-4">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="agent-temperature"
                    className="text-xs font-medium text-[var(--color-ink)]"
                  >
                    Temperature
                  </label>
                  <StatusBadge status="planned" label="Planned" />
                </div>
                <input
                  id="agent-temperature"
                  type="range"
                  min={0}
                  max={1}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  className="mt-3 w-full accent-[var(--color-accent)]"
                />
                <p className="mt-1.5 text-xs text-[var(--color-muted)]">
                  Value:{' '}
                  <span className="font-mono text-[var(--color-ink)]">
                    {temperature}
                  </span>{' '}
                  (per-request temperature override not yet exposed by backend).
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="space-y-5">
            <div>
              <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                Retrieval Configuration
              </h2>
              <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                Configure how many document chunks are retrieved per query.
              </p>
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/60 p-4">
                <div className="flex items-center justify-between">
                  <label
                    htmlFor="agent-topk"
                    className="text-xs font-medium text-[var(--color-ink)]"
                  >
                    Retrieved chunks (top_k)
                  </label>
                  <StatusBadge status="active" label="Live" />
                </div>
                <input
                  id="agent-topk"
                  type="number"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) =>
                    setTopK(
                      Math.min(10, Math.max(1, Number(e.target.value) || 1)),
                    )
                  }
                  className="mt-2.5 w-24 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-3 py-1.5 font-mono text-sm text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none"
                />
                <p className="mt-2 text-xs text-[var(--color-muted)]">
                  Number of matching chunks (1–10) sent as context to{' '}
                  <code className="font-mono text-[var(--color-accent-secondary)]">
                    POST /chat/
                  </code>
                  .
                </p>
              </div>

              <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/60 p-4">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-[var(--color-ink)]">
                    Chunk size &amp; overlap
                  </span>
                  <StatusBadge status="planned" label="Planned" />
                </div>
                <div className="mt-2.5 flex gap-3">
                  <div>
                    <label
                      htmlFor="agent-chunk-size"
                      className="block text-[11px] text-[var(--color-muted)]"
                    >
                      Size
                    </label>
                    <input
                      id="agent-chunk-size"
                      type="number"
                      value={chunkSize}
                      onChange={(e) => setChunkSize(Number(e.target.value))}
                      className="mt-1 w-24 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-1.5 font-mono text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none"
                    />
                  </div>
                  <div>
                    <label
                      htmlFor="agent-chunk-overlap"
                      className="block text-[11px] text-[var(--color-muted)]"
                    >
                      Overlap
                    </label>
                    <input
                      id="agent-chunk-overlap"
                      type="number"
                      value={chunkOverlap}
                      onChange={(e) => setChunkOverlap(Number(e.target.value))}
                      className="mt-1 w-24 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-1.5 font-mono text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none"
                    />
                  </div>
                </div>
                <p className="mt-2 text-xs text-[var(--color-muted)]">
                  Per-agent splitter overrides are not yet exposed by the
                  ingestion API.
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 5 && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                  Test Agent
                </h2>
                <p className="text-xs text-[var(--color-muted)]">
                  Live RAG query against{' '}
                  <span className="font-medium text-[var(--color-ink)]">
                    {selectedDoc ? selectedDoc.filename : 'all indexed documents'}
                  </span>{' '}
                  (top_k={topK}).
                </p>
              </div>
              <StatusBadge status="active" label="Live POST /chat/" />
            </div>

            <div className="min-h-[240px] max-h-[400px] space-y-4 overflow-y-auto rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/70 p-4">
              {testMessages.length === 0 ? (
                <p className="py-16 text-center text-xs text-[var(--color-muted)]">
                  Send a test question below to inspect retrieved sources and
                  page citations.
                </p>
              ) : (
                testMessages.map((m) => (
                  <MessageBubble key={m.id} message={m} />
                ))
              )}
            </div>

            <form onSubmit={handleTestSend} className="flex gap-2">
              <input
                type="text"
                value={testQuery}
                onChange={(e) => setTestQuery(e.target.value)}
                aria-label="Test question"
                placeholder="Ask a test question..."
                className="flex-1 rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-3.5 py-2 text-sm text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/75 focus:border-[var(--color-accent)] focus:bg-[var(--color-elevated)]/60 focus:outline-none"
              />
              <PrimaryButton
                type="submit"
                size="md"
                disabled={!testQuery.trim() || isTesting}
              >
                <Send className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Send</span>
              </PrimaryButton>
            </form>
          </div>
        )}

        {step === 6 && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                Review Configuration
              </h2>
              <StatusBadge status="planned" label="Persistence Planned" />
            </div>

            <dl className="grid gap-4 rounded-xl border border-[var(--color-border)] bg-[var(--color-canvas)]/60 p-4 text-xs sm:grid-cols-2">
              <div>
                <dt className="text-[var(--color-muted)]">Agent Name</dt>
                <dd className="mt-1 font-medium text-[var(--color-ink)]">
                  {name.trim() || 'Untitled Agent'}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Model</dt>
                <dd className="mt-1 font-mono font-medium text-[var(--color-ink)]">
                  Ollama · qwen3:4b
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Knowledge Scope</dt>
                <dd className="mt-1 font-medium text-[var(--color-ink)]">
                  {selectedDoc
                    ? selectedDoc.filename
                    : `All indexed documents (${documents.length})`}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">
                  Retrieved Chunks (top_k)
                </dt>
                <dd className="mt-1 font-mono font-medium text-[var(--color-ink)]">
                  {topK}
                </dd>
              </div>
            </dl>

            <div className="flex items-start gap-2.5 rounded-xl border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] p-3.5 text-xs text-[var(--color-ink)]">
              <Info
                className="mt-0.5 h-4 w-4 shrink-0 text-[var(--color-accent-secondary)]"
                aria-hidden="true"
              />
              <p className="leading-relaxed">
                Saving and activating named agents is not yet supported by the
                FastAPI backend. Uploaded documents and live RAG testing are
                fully active.
              </p>
            </div>
          </div>
        )}
      </Card>

      {/* Step Footer Navigation */}
      <div className="flex items-center justify-between">
        <SecondaryButton
          size="md"
          onClick={() => setStep((s) => Math.max(1, s - 1))}
          disabled={step === 1}
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Previous</span>
        </SecondaryButton>

        {step < STEPS.length && (
          <PrimaryButton
            size="md"
            onClick={() => setStep((s) => Math.min(STEPS.length, s + 1))}
          >
            <span>Next</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </PrimaryButton>
        )}
      </div>
    </div>
  )
}
