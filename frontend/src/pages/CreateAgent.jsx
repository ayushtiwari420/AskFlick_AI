import { useEffect, useState } from 'react'
import { ArrowLeft, ArrowRight, Check, Info, Send } from 'lucide-react'
import MessageBubble from '../components/chat/MessageBubble'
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

  return (
    <div className="space-y-6">
      <PageHeader
        title="Create Agent"
        description="Configure an organization-specific AI assistant and test it against your documents."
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
                  className={`inline-flex items-center gap-2 rounded-md border px-3 py-1.5 text-xs font-medium transition-colors ${
                    isCurrent
                      ? 'border-[#E87936] bg-[#FCEBDD] text-[#24231F]'
                      : isDone
                        ? 'border-[#E9E6DF] bg-white text-[#24231F]'
                        : 'border-[#E9E6DF] bg-[#F8F7F4] text-[#858078] hover:text-[#24231F]'
                  }`}
                >
                  <span
                    className={`flex h-4 w-4 items-center justify-center rounded-full text-[10px] ${
                      isCurrent
                        ? 'bg-[#E87936] text-white'
                        : isDone
                          ? 'bg-emerald-600 text-white'
                          : 'bg-[#E9E6DF] text-[#858078]'
                    }`}
                  >
                    {isDone ? <Check className="h-2.5 w-2.5" /> : s.id}
                  </span>
                  <span>{s.title}</span>
                </button>
              </li>
            )
          })}
        </ol>
      </nav>

      {/* Step Content */}
      <div className="rounded-lg border border-[#E9E6DF] bg-white p-6">
        {step === 1 && (
          <div className="space-y-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#24231F]">
                Basic Information
              </h2>
              <StatusBadge status="planned" label="Draft · Local Only" />
            </div>

            <div className="space-y-4">
              <div>
                <label className="block text-xs font-medium text-[#24231F]">
                  Agent name
                </label>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g., HR Policy Assistant"
                  className="mt-1.5 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 py-2 text-sm text-[#24231F] placeholder:text-[#858078] focus:border-[#E87936] focus:bg-white focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#24231F]">
                  Description
                </label>
                <input
                  type="text"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Answers employee questions from company policy PDFs."
                  className="mt-1.5 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 py-2 text-sm text-[#24231F] placeholder:text-[#858078] focus:border-[#E87936] focus:bg-white focus:outline-none"
                />
              </div>

              <div>
                <label className="block text-xs font-medium text-[#24231F]">
                  System instructions
                </label>
                <textarea
                  rows={4}
                  value={systemInstructions}
                  onChange={(e) => setSystemInstructions(e.target.value)}
                  placeholder="You are an internal company assistant. Answer concisely and cite the exact policy document..."
                  className="mt-1.5 w-full rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 py-2 text-sm text-[#24231F] placeholder:text-[#858078] focus:border-[#E87936] focus:bg-white focus:outline-none"
                />
                <p className="mt-1 text-[11px] text-[#858078]">
                  Custom per-agent system prompts are planned; the backend currently uses a unified RAG prompt.
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 2 && (
          <div className="space-y-5">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#24231F]">
                  Knowledge Configuration
                </h2>
                <p className="mt-0.5 text-xs text-[#858078]">
                  Upload PDFs to the backend vector store or scope testing to a specific document.
                </p>
              </div>
              <StatusBadge status="active" label="Live Backend" />
            </div>

            <FileUploader onUploadComplete={reloadDocuments} />

            {documents.length > 0 && (
              <div className="space-y-3">
                <div>
                  <label className="block text-xs font-medium text-[#24231F]">
                    Scope test queries to document
                  </label>
                  <select
                    value={selectedDocumentId}
                    onChange={(e) => setSelectedDocumentId(e.target.value)}
                    className="mt-1.5 w-full max-w-md rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 py-2 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none"
                  >
                    <option value="">All indexed documents</option>
                    {documents
                      .filter((d) => d.status === 'indexed')
                      .map((doc) => (
                        <option key={doc.document_id} value={doc.document_id}>
                          {doc.filename}
                        </option>
                      ))}
                  </select>
                </div>

                <DocumentTable documents={documents} />
              </div>
            )}
          </div>
        )}

        {step === 3 && (
          <div className="space-y-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#24231F]">
                Model Configuration
              </h2>
              <StatusBadge status="active" label="Ollama · qwen3:4b" />
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4">
                <p className="text-xs font-medium text-[#24231F]">
                  Active Language Model
                </p>
                <p className="mt-1 text-sm font-semibold text-[#24231F]">
                  qwen3:4b
                </p>
                <p className="mt-1 text-xs text-[#858078]">
                  Provided by local Ollama runtime.
                </p>
              </div>

              <div className="rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-[#24231F]">
                    Temperature
                  </label>
                  <StatusBadge status="planned" label="Planned" />
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                  className="mt-3 w-full accent-[#E87936]"
                />
                <p className="mt-1 text-xs text-[#858078]">
                  Value: {temperature} (per-request temperature override not yet exposed by backend).
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 4 && (
          <div className="space-y-5">
            <h2 className="text-sm font-semibold text-[#24231F]">
              Retrieval Configuration
            </h2>

            <div className="grid gap-4 sm:grid-cols-2">
              <div className="rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-[#24231F]">
                    Retrieved chunks (top_k)
                  </label>
                  <StatusBadge status="active" label="Live" />
                </div>
                <input
                  type="number"
                  min={1}
                  max={10}
                  value={topK}
                  onChange={(e) =>
                    setTopK(Math.min(10, Math.max(1, Number(e.target.value) || 1)))
                  }
                  className="mt-2 w-24 rounded-md border border-[#E9E6DF] bg-white px-2.5 py-1.5 text-sm text-[#24231F]"
                />
                <p className="mt-1.5 text-xs text-[#858078]">
                  Number of matching chunks (1–10) sent as context to POST /chat/.
                </p>
              </div>

              <div className="rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-medium text-[#24231F]">
                    Chunk size &amp; overlap
                  </label>
                  <StatusBadge status="planned" label="Planned" />
                </div>
                <div className="mt-2 flex gap-3">
                  <div>
                    <span className="block text-[11px] text-[#858078]">
                      Size
                    </span>
                    <input
                      type="number"
                      value={chunkSize}
                      onChange={(e) => setChunkSize(Number(e.target.value))}
                      className="mt-1 w-24 rounded-md border border-[#E9E6DF] bg-white px-2.5 py-1 text-xs text-[#24231F]"
                    />
                  </div>
                  <div>
                    <span className="block text-[11px] text-[#858078]">
                      Overlap
                    </span>
                    <input
                      type="number"
                      value={chunkOverlap}
                      onChange={(e) => setChunkOverlap(Number(e.target.value))}
                      className="mt-1 w-24 rounded-md border border-[#E9E6DF] bg-white px-2.5 py-1 text-xs text-[#24231F]"
                    />
                  </div>
                </div>
                <p className="mt-1.5 text-xs text-[#858078]">
                  Per-agent splitter overrides are not yet exposed by the ingestion API.
                </p>
              </div>
            </div>
          </div>
        )}

        {step === 5 && (
          <div className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[#24231F]">
                  Test Agent
                </h2>
                <p className="text-xs text-[#858078]">
                  Live RAG query against{' '}
                  {selectedDoc ? selectedDoc.filename : 'all indexed documents'}{' '}
                  (top_k={topK}).
                </p>
              </div>
              <StatusBadge status="active" label="Live POST /chat/" />
            </div>

            <div className="min-h-[220px] max-h-[380px] space-y-4 overflow-y-auto rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4">
              {testMessages.length === 0 ? (
                <p className="py-12 text-center text-xs text-[#858078]">
                  Send a test question below to inspect retrieved sources and page citations.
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
                placeholder="Ask a test question..."
                className="flex-1 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3 py-2 text-sm text-[#24231F] placeholder:text-[#858078] focus:border-[#E87936] focus:bg-white focus:outline-none"
              />
              <button
                type="submit"
                disabled={!testQuery.trim() || isTesting}
                className="inline-flex items-center gap-1.5 rounded-md bg-[#E87936] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429] disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Send</span>
              </button>
            </form>
          </div>
        )}

        {step === 6 && (
          <div className="space-y-5">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#24231F]">
                Review Configuration
              </h2>
              <StatusBadge status="planned" label="Persistence Planned" />
            </div>

            <dl className="grid gap-4 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] p-4 text-xs sm:grid-cols-2">
              <div>
                <dt className="text-[#858078]">Agent Name</dt>
                <dd className="mt-1 font-medium text-[#24231F]">
                  {name || 'Untitled Agent'}
                </dd>
              </div>
              <div>
                <dt className="text-[#858078]">Model</dt>
                <dd className="mt-1 font-medium text-[#24231F]">
                  Ollama · qwen3:4b
                </dd>
              </div>
              <div>
                <dt className="text-[#858078]">Knowledge Scope</dt>
                <dd className="mt-1 font-medium text-[#24231F]">
                  {selectedDoc
                    ? selectedDoc.filename
                    : `All indexed documents (${documents.length})`}
                </dd>
              </div>
              <div>
                <dt className="text-[#858078]">Retrieved Chunks (top_k)</dt>
                <dd className="mt-1 font-medium text-[#24231F]">{topK}</dd>
              </div>
            </dl>

            <div className="flex items-start gap-2.5 rounded-md border border-[#E9E6DF] bg-[#FCEBDD]/50 p-3.5 text-xs text-[#24231F]">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#E87936]" aria-hidden="true" />
              <p>
                Saving and activating named agents is not yet supported by the FastAPI backend. Uploaded documents and live RAG testing are fully active.
              </p>
            </div>
          </div>
        )}
      </div>

      {/* Step Footer Navigation */}
      <div className="flex items-center justify-between">
        <button
          type="button"
          onClick={() => setStep((s) => Math.max(1, s - 1))}
          disabled={step === 1}
          className="inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-white px-3.5 py-2 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] disabled:opacity-40"
        >
          <ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Previous</span>
        </button>

        {step < STEPS.length && (
          <button
            type="button"
            onClick={() => setStep((s) => Math.min(STEPS.length, s + 1))}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#E87936] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429]"
          >
            <span>Next</span>
            <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        )}
      </div>
    </div>
  )
}
