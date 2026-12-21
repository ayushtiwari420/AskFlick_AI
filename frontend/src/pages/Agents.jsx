import { Link } from 'react-router-dom'
import { Bot, Info, Plus } from 'lucide-react'
import { PrimaryButton } from '../components/common/Button'
import Card from '../components/common/Card'
import EmptyState from '../components/common/EmptyState'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'

export default function Agents() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="Agents"
        description="Build and manage organization-specific AI assistants grounded in your documents."
        actions={
          <Link to="/agents/new">
            <PrimaryButton size="sm">
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Create Agent</span>
            </PrimaryButton>
          </Link>
        }
      />

      <Card className="flex flex-wrap items-start justify-between gap-3 p-4">
        <div className="flex items-start gap-3 text-xs text-[var(--color-muted)]">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
            <Info className="h-4 w-4" aria-hidden="true" />
          </div>
          <p className="leading-relaxed">
            Persistent multi-agent storage is{' '}
            <strong className="font-semibold text-[var(--color-ink)]">
              planned
            </strong>{' '}
            for a future backend release. You can use the{' '}
            <Link
              to="/agents/new"
              className="font-medium text-[var(--color-accent-secondary)] underline underline-offset-2 hover:text-[var(--color-ink)]"
            >
              Create Agent
            </Link>{' '}
            wizard right now to upload documents, configure retrieval, and test
            live RAG queries.
          </p>
        </div>
        <StatusBadge status="planned" label="Persistence Planned" />
      </Card>

      <EmptyState
        icon={Bot}
        title="No saved agents yet"
        description="Configure an organization-specific assistant by uploading company PDFs, tuning retrieval top-k, and testing live RAG responses against your knowledge base."
        action={
          <Link to="/agents/new">
            <PrimaryButton size="md">
              <Plus className="h-4 w-4" aria-hidden="true" />
              <span>Create Agent</span>
            </PrimaryButton>
          </Link>
        }
      />
    </div>
  )
}
