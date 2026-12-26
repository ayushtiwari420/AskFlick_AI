import { Archive, Bot, FileText, MessageSquare, Settings, Wrench } from 'lucide-react'
import StatusBadge from '../common/StatusBadge'

function formatScopeLabel(agent) {
  if (agent.document_scope_mode === 'none') return 'No docs'
  if (agent.document_scope_mode === 'selected') {
    const count = agent.allowed_document_ids?.length || 0
    return `${count} doc${count === 1 ? '' : 's'}`
  }
  return 'All docs'
}

export default function AgentCard({ agent, onEdit, onChat, onArchive }) {
  const isArchived = agent.status === 'archived'

  return (
    <article className="flex flex-col justify-between rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 transition-colors hover:border-[var(--color-accent)]/45">
      <div>
        <div className="flex items-start justify-between gap-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
              <Bot className="h-4 w-4" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <h3 className="truncate text-sm font-semibold text-[var(--color-ink)]">
                  {agent.name}
                </h3>
                {agent.is_default && (
                  <span className="shrink-0 rounded-md bg-[var(--color-accent-soft)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--color-accent-secondary)]">
                    Default
                  </span>
                )}
              </div>
              <p className="truncate text-xs text-[var(--color-muted)]">
                {agent.model_name} · v{agent.current_version}
              </p>
            </div>
          </div>
          <StatusBadge
            status={isArchived ? 'failed' : 'indexed'}
            label={isArchived ? 'Archived' : 'Active'}
          />
        </div>

        {agent.description && (
          <p className="mt-3 line-clamp-2 text-xs leading-relaxed text-[var(--color-muted)]">
            {agent.description}
          </p>
        )}
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--color-border)]/70 pt-3">
        <div className="flex flex-wrap items-center gap-3 text-xs text-[var(--color-muted)]">
          <span className="inline-flex items-center gap-1">
            <Wrench className="h-3.5 w-3.5" aria-hidden="true" />
            {agent.allowed_tools?.length || 0} tools
          </span>
          <span className="inline-flex items-center gap-1">
            <FileText className="h-3.5 w-3.5" aria-hidden="true" />
            {formatScopeLabel(agent)}
          </span>
          <span className="rounded bg-[var(--color-elevated)] px-1.5 py-0.5 text-[11px] text-[var(--color-ink)]">
            {agent.retrieval_strategy}
          </span>
        </div>

        <div className="flex items-center gap-1">
          {!isArchived && onChat && (
            <button
              type="button"
              onClick={() => onChat(agent)}
              className="inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium text-[var(--color-ink)] transition-colors hover:bg-[var(--color-elevated)]"
            >
              <MessageSquare
                className="h-3 w-3 text-[var(--color-accent-secondary)]"
                aria-hidden="true"
              />
              <span>Chat</span>
            </button>
          )}
          {!isArchived && onEdit && (
            <button
              type="button"
              onClick={() => onEdit(agent)}
              aria-label={`Edit ${agent.name}`}
              className="rounded-lg p-1.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)]"
            >
              <Settings className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
          {!agent.is_default && !isArchived && onArchive && (
            <button
              type="button"
              onClick={() => onArchive(agent)}
              aria-label={`Archive ${agent.name}`}
              className="rounded-lg p-1.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-error-soft)] hover:text-[var(--color-error-ink)]"
            >
              <Archive className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </article>
  )
}
