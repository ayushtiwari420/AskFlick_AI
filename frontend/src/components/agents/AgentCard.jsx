import { Bot, FileText, Play, Settings, Trash2 } from 'lucide-react'
import StatusBadge from '../common/StatusBadge'

export default function AgentCard({ agent, onConfigure, onTest, onDelete }) {
  return (
    <article className="rounded-lg border border-[#E9E6DF] bg-white p-5 transition-colors hover:border-[#858078]/50">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-[#FCEBDD] text-[#E87936]">
            <Bot className="h-4 w-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <h3 className="truncate text-sm font-semibold text-[#24231F]">
              {agent.name}
            </h3>
            <p className="text-xs text-[#858078]">{agent.model || 'qwen3:4b'}</p>
          </div>
        </div>
        <StatusBadge status={agent.status || 'planned'} />
      </div>

      {agent.description && (
        <p className="mt-3 line-clamp-2 text-xs leading-relaxed text-[#858078]">
          {agent.description}
        </p>
      )}

      <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#E9E6DF] pt-3">
        <div className="flex items-center gap-4 text-xs text-[#858078]">
          <span className="inline-flex items-center gap-1">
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
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-xs font-medium text-[#24231F] hover:bg-[#F0EEE9]"
            >
              <Play className="h-3 w-3 text-[#E87936]" aria-hidden="true" />
              <span>Test</span>
            </button>
          )}
          {onConfigure && (
            <button
              type="button"
              onClick={() => onConfigure(agent)}
              aria-label={`Configure ${agent.name}`}
              className="rounded-md p-1.5 text-[#858078] hover:bg-[#F0EEE9] hover:text-[#24231F]"
            >
              <Settings className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
          {onDelete && (
            <button
              type="button"
              onClick={() => onDelete(agent)}
              aria-label={`Delete ${agent.name}`}
              className="rounded-md p-1.5 text-[#858078] hover:bg-red-50 hover:text-red-600"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </article>
  )
}
