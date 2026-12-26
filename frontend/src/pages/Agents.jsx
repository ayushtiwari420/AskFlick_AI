import { useCallback, useEffect, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { Bot, Check, Loader2, Plus, X } from 'lucide-react'
import AgentCard from '../components/agents/AgentCard'
import ConfirmationDialog from '../components/common/ConfirmationDialog'
import EmptyState from '../components/common/EmptyState'
import ErrorBanner from '../components/common/ErrorBanner'
import PageHeader from '../components/common/PageHeader'
import { archiveAgent, listAgents } from '../services/agentService'

export default function Agents() {
  const navigate = useNavigate()
  const location = useLocation()
  const [agents, setAgents] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [successNotice, setSuccessNotice] = useState(() =>
    location.state?.createdAgentName
      ? `Agent "${location.state.createdAgentName}" created successfully.`
      : '',
  )
  const [includeArchived, setIncludeArchived] = useState(false)
  const [archiveTarget, setArchiveTarget] = useState(null)
  const [isArchiving, setIsArchiving] = useState(false)

  useEffect(() => {
    if (location.state?.createdAgentName) {
      navigate('/agents', { replace: true, state: {} })
    }
  }, [location.state, navigate])

  const loadAgents = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const data = await listAgents({ includeArchived })
      setAgents(data.agents || [])
    } catch (err) {
      setError(err.message || 'Failed to load agents.')
    } finally {
      setLoading(false)
    }
  }, [includeArchived])

  useEffect(() => {
    loadAgents()
  }, [loadAgents])

  const handleConfirmArchive = async () => {
    if (!archiveTarget || isArchiving) return
    setIsArchiving(true)
    try {
      await archiveAgent(archiveTarget.agent_id)
      setArchiveTarget(null)
      await loadAgents()
    } catch (err) {
      setError(err.message || 'Failed to archive agent.')
      setArchiveTarget(null)
    } finally {
      setIsArchiving(false)
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="My Agents"
        description="Build, version, and run organization-specific AI agents with controlled tools and document scopes."
        actions={
          <div className="flex items-center gap-3">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-[var(--color-muted)]">
              <input
                type="checkbox"
                checked={includeArchived}
                onChange={(e) => setIncludeArchived(e.target.checked)}
                className="rounded border-[var(--color-border)] accent-[var(--color-accent)]"
              />
              <span>Show archived</span>
            </label>
            <Link
              to="/agents/create"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--color-accent)] px-3.5 py-2 text-xs font-medium text-white shadow-sm shadow-[var(--color-accent)]/25 transition-colors hover:bg-[var(--color-accent-hover)]"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Create Agent</span>
            </Link>
          </div>
        }
      />

      {error && <ErrorBanner title="Agent registry error" message={error} />}

      {successNotice && (
        <div
          role="status"
          className="flex items-center justify-between gap-3 rounded-xl border border-[var(--color-success)]/35 bg-[var(--color-success-soft)] px-4 py-3 text-xs text-[var(--color-success-ink)]"
        >
          <span className="flex items-center gap-2">
            <Check className="h-4 w-4 shrink-0" aria-hidden="true" />
            <span>{successNotice}</span>
          </span>
          <button
            type="button"
            onClick={() => setSuccessNotice('')}
            aria-label="Dismiss notification"
            className="rounded p-0.5 hover:bg-black/15"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}

      {loading ? (
        <div className="flex items-center justify-center rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] py-14 text-xs text-[var(--color-muted)]">
          <Loader2
            className="mr-2 h-4 w-4 animate-spin text-[var(--color-accent-secondary)]"
            aria-hidden="true"
          />
          <span>Loading agents...</span>
        </div>
      ) : agents.length === 0 ? (
        <EmptyState
          icon={Bot}
          title="No agents found"
          description="Create a custom assistant with specific instructions, approved models, tools, and document scope."
          action={
            <Link
              to="/agents/create"
              className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--color-accent)] px-4 py-2 text-xs font-medium text-white shadow-sm shadow-[var(--color-accent)]/25 transition-colors hover:bg-[var(--color-accent-hover)]"
            >
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Create Agent</span>
            </Link>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          {agents.map((agent) => (
            <AgentCard
              key={agent.agent_id}
              agent={agent}
              onChat={(item) =>
                navigate(`/?agentId=${encodeURIComponent(item.agent_id)}`)
              }
              onEdit={(item) =>
                navigate(`/agents/${encodeURIComponent(item.agent_id)}/edit`)
              }
              onArchive={(item) => setArchiveTarget(item)}
            />
          ))}
        </div>
      )}

      <ConfirmationDialog
        open={Boolean(archiveTarget)}
        title="Archive agent?"
        message={
          archiveTarget
            ? `Archiving "${archiveTarget.name}" prevents new runs with this agent while preserving its conversation history and configuration versions.`
            : ''
        }
        confirmLabel={isArchiving ? 'Archiving...' : 'Archive'}
        onConfirm={handleConfirmArchive}
        onCancel={() => setArchiveTarget(null)}
      />
    </div>
  )
}
