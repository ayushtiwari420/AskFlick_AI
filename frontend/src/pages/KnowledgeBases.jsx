import { Database } from 'lucide-react'
import PageHeader from '../components/common/PageHeader'
import WorkspacePlaceholder from '../components/common/WorkspacePlaceholder'

export default function KnowledgeBases() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="Knowledge Bases"
        description="Organize indexed collections and vector store configurations."
      />
      <WorkspacePlaceholder
        icon={Database}
        title="Vector collections"
        description="Dedicated multi-collection knowledge base management and per-collection indexing settings are planned for a future backend release. Currently, all uploaded PDFs are indexed into the unified ChromaDB collection on the Documents page."
        status="planned"
        statusLabel="Planned"
      />
    </div>
  )
}
