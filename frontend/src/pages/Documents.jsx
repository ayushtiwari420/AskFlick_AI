import { useEffect, useRef, useState } from 'react'
import { FileText, RefreshCw, Search, Upload } from 'lucide-react'
import { PrimaryButton, SecondaryButton } from '../components/common/Button'
import ConfirmationDialog from '../components/common/ConfirmationDialog'
import EmptyState from '../components/common/EmptyState'
import ErrorBanner from '../components/common/ErrorBanner'
import LoadingState from '../components/common/LoadingState'
import PageHeader from '../components/common/PageHeader'
import DocumentTable from '../components/documents/DocumentTable'
import FileUploader from '../components/documents/FileUploader'
import { deleteDocument, listDocuments } from '../services/documentService'

export default function Documents() {
  const uploaderRef = useRef(null)
  const [documents, setDocuments] = useState([])
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState('')
  const [searchQuery, setSearchQuery] = useState('')
  const [statusFilter, setStatusFilter] = useState('all')
  const [deleteTarget, setDeleteTarget] = useState(null)
  const [isDeleting, setIsDeleting] = useState(false)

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

  const handleConfirmDelete = async () => {
    if (!deleteTarget || isDeleting) return
    setIsDeleting(true)
    setError('')
    try {
      await deleteDocument(deleteTarget.document_id)
      setDeleteTarget(null)
      await refreshDocuments()
    } catch (err) {
      setError(err.message || 'Failed to delete document.')
      setDeleteTarget(null)
    } finally {
      setIsDeleting(false)
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Documents"
        description="Manage your uploaded PDFs and monitor their indexing status in ChromaDB."
        actions={
          <>
            <SecondaryButton
              size="sm"
              onClick={refreshDocuments}
              disabled={isLoading}
            >
              <RefreshCw
                className={`h-3.5 w-3.5 text-[var(--color-muted)] ${isLoading ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </SecondaryButton>

            <PrimaryButton
              size="sm"
              onClick={() => uploaderRef.current?.openFilePicker()}
            >
              <Upload className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Upload Documents</span>
            </PrimaryButton>
          </>
        }
      />

      <FileUploader
        triggerRef={uploaderRef}
        onUploadComplete={refreshDocuments}
      />

      <ErrorBanner title="Unable to load documents" message={error} />

      {/* Document Library */}
      <section className="space-y-3.5">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <h2 className="text-xs font-semibold tracking-wider text-[var(--color-muted)] uppercase">
            Document Library ({documents.length})
          </h2>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex-1 sm:w-60 sm:flex-initial">
              <Search
                className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-[var(--color-muted)]"
                aria-hidden="true"
              />
              <input
                type="search"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                aria-label="Search documents"
                placeholder="Search documents..."
                className="h-8 w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] pr-3 pl-8 text-xs text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/75 focus:border-[var(--color-accent)] focus:outline-none"
              />
            </div>

            <select
              aria-label="Filter by status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="h-8 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 text-xs text-[var(--color-ink)] focus:border-[var(--color-accent)] focus:outline-none"
            >
              <option
                value="all"
                className="bg-[var(--color-surface)] text-[var(--color-ink)]"
              >
                All statuses
              </option>
              <option
                value="indexed"
                className="bg-[var(--color-surface)] text-[var(--color-ink)]"
              >
                Indexed
              </option>
              <option
                value="processing"
                className="bg-[var(--color-surface)] text-[var(--color-ink)]"
              >
                Processing
              </option>
              <option
                value="failed"
                className="bg-[var(--color-surface)] text-[var(--color-ink)]"
              >
                Failed
              </option>
            </select>
          </div>
        </div>

        {isLoading && documents.length === 0 ? (
          <LoadingState
            label="Loading documents..."
            description="Fetching indexed PDFs and metadata from the backend."
          />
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
          <DocumentTable
            documents={filteredDocuments}
            onDeleteRequest={(doc) => setDeleteTarget(doc)}
          />
        )}
      </section>

      <ConfirmationDialog
        open={Boolean(deleteTarget)}
        title="Delete document?"
        message={
          deleteTarget
            ? `Deleting "${deleteTarget.filename}" permanently removes the PDF, its ChromaDB vectors, and its lexical search index.`
            : ''
        }
        confirmLabel={isDeleting ? 'Deleting...' : 'Delete'}
        onConfirm={handleConfirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />
    </div>
  )
}
