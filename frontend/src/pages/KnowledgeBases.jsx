import { Database } from 'lucide-react'
import PageHeader from '../components/common/PageHeader'
import WorkspacePlaceholder from '../components/common/WorkspacePlaceholder'

export default function KnowledgeBases() {
  return (
    <div>
      <PageHeader
        title="Knowledge Bases"
        description="Organize indexed collections and vector store configurations."
      />
      <WorkspacePlaceholder
        icon={Database}
        title="Vector collections"
        description="Knowledge base collections and indexing settings will be managed here."
      />
    </div>
  )
}
