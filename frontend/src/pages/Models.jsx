import { useEffect, useState } from 'react'
import { Bot, Cloud, Cpu, Layers, Loader2, RefreshCw } from 'lucide-react'
import { SecondaryButton } from '../components/common/Button'
import Card from '../components/common/Card'
import ConfigurationPanel from '../components/common/ConfigurationPanel'
import ErrorBanner from '../components/common/ErrorBanner'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'
import { listApprovedModels } from '../services/agentService'
import { getSystemHealth } from '../services/systemHealthService'

export default function Models() {
  const [health, setHealth] = useState(null)
  const [approvedModels, setApprovedModels] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const loadModelState = async () => {
    setLoading(true)
    setError('')
    try {
      const [healthData, modelsData] = await Promise.all([
        getSystemHealth(),
        listApprovedModels(),
      ])
      setHealth(healthData)
      setApprovedModels(modelsData?.models || [])
    } catch (err) {
      setError(
        err.message ||
          'Failed to fetch active provider and model configuration from the backend.',
      )
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadModelState()
  }, [])

  const llm = health?.services?.llm || health?.services?.ollama
  const embedding = health?.services?.embedding

  return (
    <div className="space-y-6">
      <PageHeader
        title="Models"
        description="Inspect active backend LLM and embedding providers along with approved custom agent models."
        actions={
          <SecondaryButton
            size="sm"
            onClick={loadModelState}
            disabled={loading}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-[var(--color-muted)] ${loading ? 'animate-spin' : ''}`}
              aria-hidden="true"
            />
            <span>Refresh</span>
          </SecondaryButton>
        }
      />

      {error && <ErrorBanner title="Model status error" message={error} />}

      {loading && !health ? (
        <div className="flex items-center justify-center rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] py-14 text-xs text-[var(--color-muted)]">
          <Loader2
            className="mr-2 h-4 w-4 animate-spin text-[var(--color-accent-secondary)]"
            aria-hidden="true"
          />
          <span>Loading model configuration...</span>
        </div>
      ) : (
        <div className="space-y-4">
          <ConfigurationPanel
            icon={Cpu}
            title="Active LLM Inference Provider"
            description={
              llm?.message ||
              'Primary language model provider configured in the FastAPI backend.'
            }
            status={llm?.status || 'unavailable'}
            statusLabel={
              llm?.ready
                ? 'Ready'
                : llm?.status
                  ? llm.status
                  : 'Unavailable'
            }
          >
            <dl className="grid gap-4 text-xs sm:grid-cols-3">
              <div>
                <dt className="text-[var(--color-muted)]">Provider</dt>
                <dd className="mt-1 font-medium text-[var(--color-ink)]">
                  {llm?.provider || '—'}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Configured Model</dt>
                <dd className="mt-1 font-mono font-medium text-[var(--color-ink)]">
                  {llm?.model || '—'}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Readiness</dt>
                <dd className="mt-1 text-[var(--color-muted)]">
                  {llm?.inference_readiness || (llm?.ready ? 'ready' : 'unavailable')}
                </dd>
              </div>
            </dl>
          </ConfigurationPanel>

          <ConfigurationPanel
            icon={Layers}
            title="Active Embedding Provider"
            description={
              embedding?.message ||
              'Dedicated embedding model used for PDF ingestion and dense vector search.'
            }
            status={embedding?.status || 'unavailable'}
            statusLabel={
              embedding?.ready
                ? 'Ready'
                : embedding?.status
                  ? embedding.status
                  : 'Unavailable'
            }
          >
            <dl className="grid gap-4 text-xs sm:grid-cols-3">
              <div>
                <dt className="text-[var(--color-muted)]">Provider</dt>
                <dd className="mt-1 font-medium text-[var(--color-ink)]">
                  {embedding?.provider || '—'}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Embedding Model</dt>
                <dd className="mt-1 font-mono font-medium text-[var(--color-accent-secondary)]">
                  {embedding?.model || '—'}
                </dd>
              </div>
              <div>
                <dt className="text-[var(--color-muted)]">Readiness</dt>
                <dd className="mt-1 text-[var(--color-muted)]">
                  {embedding?.inference_readiness || (embedding?.ready ? 'ready' : 'unavailable')}
                </dd>
              </div>
            </dl>
          </ConfigurationPanel>

          <Card className="p-5">
            <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--color-border)]/70 pb-4">
              <div className="flex items-start gap-3">
                <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-elevated)] text-[var(--color-accent-secondary)]">
                  <Cloud className="h-4 w-4" aria-hidden="true" />
                </div>
                <div>
                  <h2 className="text-sm font-semibold text-[var(--color-ink)]">
                    Approved Agent Models ({approvedModels.length})
                  </h2>
                  <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                    Server-enforced allowlist of models selectable when creating or editing custom agents.
                  </p>
                </div>
              </div>
              <StatusBadge status="healthy" label="Allowlist Active" />
            </div>

            <div className="mt-4 grid gap-2.5 sm:grid-cols-2">
              {approvedModels.map((model) => (
                <div
                  key={model.id}
                  className="flex items-center justify-between gap-3 rounded-lg border border-[var(--color-border)]/80 bg-[var(--color-canvas)]/70 px-3 py-2.5 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <Bot
                      className="h-3.5 w-3.5 shrink-0 text-[var(--color-accent-secondary)]"
                      aria-hidden="true"
                    />
                    <div className="min-w-0">
                      <p className="truncate font-medium text-[var(--color-ink)]">
                        {model.label}
                      </p>
                      <p className="truncate font-mono text-[11px] text-[var(--color-muted)]">
                        {model.id}
                      </p>
                    </div>
                  </div>
                  <span className="shrink-0 rounded bg-[var(--color-elevated)] px-2 py-0.5 text-[10px] font-medium text-[var(--color-muted)] uppercase">
                    {model.provider}
                  </span>
                </div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}
