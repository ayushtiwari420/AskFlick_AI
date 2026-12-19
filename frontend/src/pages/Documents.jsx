import { useEffect, useRef, useState } from 'react'
import { FileText, RefreshCw, Search, Upload } from 'lucide-react'
import EmptyState from '../components/common/EmptyState'
import ErrorBanner from '../components/common/ErrorBanner'
import PageHeader from '../components/common/PageHeader'
import DocumentTable from '../components/documents/DocumentTable'
import FileUploader from '../components/documents/FileUploader'
import { listDocuments } from '../services/documentService'

export default function Documents() {
  const uploaderRef = useRef(null)
  const [documents, setDocuments] = useState([])
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')

  const refreshDocuments = async () => {
    setIsLoading(true)
    setError('')
    try {
      const data = await listDocuments()
      setDocuments(data.documents || [])
    } catch (err) {
      setError(
        err.message ||
          'Failed to load documents. Ensure the FastAPI backend is running.',
      )
    } finally {
      setIsLoading(false)
    }
  }

  useEffect(() => {
    let active = true
    listDocuments()
      .then((data) => {
        if (active) setDocuments(data.documents || [])
      })
      .catch((err) => {
        if (active) {
          setError(
            err.message ||
              'Failed to load documents. Ensure the FastAPI backend is running.',
          )
        }
      })
      .finally(() => {
        if (active) setIsLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  const filteredDocuments = documents.filter((doc) => {
    const matchesSearch = (doc.filename || '')
      .toLowerCase()
      .includes(searchQuery.trim().toLowerCase())
    const matchesStatus =
      statusFilter === 'all' || doc.status === statusFilter
    return matchesSearch && matchesStatus
  })

  return (
    <div className="space-y-6">
      <PageHeader
        title="Documents"
        description="Manage your uploaded documents and monitor their indexing status."
        actions={
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={refreshDocuments}
              disabled={isLoading}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-white px-3 py-2 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 text-[#858078] ${isLoading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => uploaderRef.current?.openFilePicker()}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#E87936] px-3.5 py-2 text-xs font-medium text-white transition-colors hover:bg-[#CF6429] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upload Documents</span>
            </button>
          </div>
        }
      />

      <FileUploader
        triggerRef={uploaderRef}
        onUploadComplete={refreshDocuments}
      />

      <ErrorBanner title="Unable to load documents" message={error} />

      {/* Document Library */}
      <section className="space-y-3">
        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
          <h2 className="text-xs font-medium tracking-wider text-[#858078] uppercase">
            Document Library ({documents.length})
          </h2>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex-1 sm:w-56 sm:flex-initial">
              <Search
                className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[#858078]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                aria-label="Search documents"
                placeholder="Search documents..."
                className="h-8 w-full rounded-md border border-[#E9E6DF] bg-white pr-3 pl-8 text-xs text-[#24231F] placeholder:text-[#858078] focus:border-[#E87936] focus:outline-none"
              />
            </div>

            <select
              aria-label="Filter by status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="h-8 rounded-md border border-[#E9E6DF] bg-white px-2.5 text-xs text-[#24231F] focus:border-[#E87936] focus:outline-none"
            >
              <option value="all">All statuses</option>
              <option value="indexed">Indexed</option>
              <option value="processing">Processing</option>
              <option value="failed">Failed</option>
            </select>
          </div>
        </div>

        {isLoading && documents.length === 0 ? (
          <div className="rounded-lg border border-[#E9E6DF] bg-white p-8 text-center text-xs text-[#858078]">
            Loading documents...
          </div>
        ) : filteredDocuments.length === 0 ? (
          <EmptyState
            icon={FileText}
            title={
              documents.length === 0
                ? 'No documents yet'
                : 'No matching documents'
            }
            description={
              documents.length === 0
                ? 'Uploaded PDFs will appear here with their page count and indexing status.'
                : 'Try adjusting your search query or status filter.'
            }
          />
        ) : (
          <DocumentTable documents={filteredDocuments} />
        )}
      </section>
    </div>
  )
}
