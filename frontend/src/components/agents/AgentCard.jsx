import { Bot, FileText, Play, Settings, Trash2 } from 'lucide-react'
import Card from '../components/common/Card'
import StatusBadge from '../components/common/StatusBadge'

export default function AgentCard({ agent, onConfigure, onTest, onDelete }) {
  return (
    <Card
      as="article"
      className="p-5 transition-colors hover:border-[var(--color-accent)]/45"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
            <Bot className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h3 className="truncate text-sm font-semibold text-[var(--color-ink)]">
              {agent.name}
            </h3>
            <p className="font-mono text-xs text-[var(--color-muted)]">
              {agent.model || 'qwen3:4b'}
            </p>
          </div>
        </div>
        <StatusBadge status={agent.status || 'planned'} />
      </div>

      {agent.description && (
        <p className="mt-3 line-clamp-2 text-xs leading-relaxed text-[var(--color-muted)]">
          {agent.description}
        </p>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[var(--color-border)]/80 pt-3">
        <div className="flex items-center gap-4 text-xs text-[var(--color-muted)]">
          <span className="inline-flex items-center gap-1.5">
            <FileText className="h-3.5 w-3.5" aria-hidden="true" />
            {agent.documentCount ?? 0} docs
          </span>
          {agent.updatedAt && <span>Updated {agent.updatedAt}</span>}
        </div>

        <div className="flex items-center gap-1">
          {onTest && (
            <button
              type="button"
              onClick={() => onTest(agent)}
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-[var(--color-ink)] transition-colors hover:bg-[var(--color-elevated)]"
            >
              <Play
                className="h-3 w-3 text-[var(--color-accent-secondary)]"
                aria-hidden="true"
              />
              <span>Test</span>
            </button>
          )}
          {onConfigure && (
            <button
              type="button"
              onClick={() => onConfigure(agent)}
              aria-label={`Configure ${agent.name}`}
              className="rounded-lg p-1.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)]"
            >
              <Settings className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
          {onDelete && (
            <button
              type="button"
              onClick={() => onDelete(agent)}
              aria-label={`Delete ${agent.name}`}
              className="rounded-lg p-1.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-error-soft)] hover:text-[var(--color-error-ink)]"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </Card>
  )
}
