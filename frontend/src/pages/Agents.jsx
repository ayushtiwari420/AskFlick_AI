import { Link } from 'react-router-dom'
import { Bot, Info, Plus } from 'lucide-react'
import EmptyState from '../components/common/EmptyState'
import PageHeader from '../components/common/PageHeader'

export default function Agents() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="My Agents"
        description="Build and manage organization-specific AI assistants grounded in your documents."
        actions={
          <Link
            to="/agents/new"
            className="inline-flex items-center gap-1.5 rounded-md bg-[#E87936] px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429]"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Create Agent</span>
          </Link>
        }
      />

      <div className="flex items-start gap-2.5 rounded-lg border border-[#E9E6DF] bg-white p-3.5 text-xs text-[#858078]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#E87936]" aria-hidden="true" />
        <p>
          Persistent multi-agent storage is <strong className="font-medium text-[#24231F]">planned</strong> for a future backend release. You can still use the{' '}
          <Link to="/agents/new" className="font-medium text-[#E87936] hover:underline">
            Create Agent
          </Link>{' '}
          workflow to upload documents and test live RAG retrieval.
        </p>
      </div>

      <EmptyState
        icon={Bot}
        title="No agents created yet"
        description="Create an organization-specific assistant by uploading company PDFs, configuring retrieval, and testing it against your knowledge base."
        action={
          <Link
            to="/agents/new"
            className="inline-flex items-center gap-1.5 rounded-md bg-[#E87936] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429]"
          >
            <Plus className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Create Agent</span>
          </Link>
        }
      />
    </div>
  )
}
