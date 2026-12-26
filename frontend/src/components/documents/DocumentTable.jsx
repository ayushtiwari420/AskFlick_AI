import { FileText, Trash2 } from 'lucide-react'
import Card from '../common/Card'
import StatusBadge from '../common/StatusBadge'

function formatDate(value) {
  if (!value) return '—'
  const d = new Date(value)
  if (Number.isNaN(d.getTime())) return value
  return d.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

export default function DocumentTable({
  documents = [],
  onDeleteRequest,
}) {
  return (
    <Card className="overflow-hidden">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-[var(--color-border)] bg-[var(--color-sidebar)]/80 text-[11px] font-semibold tracking-wider text-[var(--color-muted)] uppercase">
              <th className="px-4 py-3">Document</th>
              <th className="px-4 py-3">File size</th>
              <th className="px-4 py-3">Pages</th>
              <th className="px-4 py-3">Uploaded</th>
              <th className="px-4 py-3">Status</th>
              {onDeleteRequest && <th className="px-4 py-3 text-right">Actions</th>}
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--color-border)]/70">
            {documents.map((doc) => (
              <tr
                key={doc.document_id}
                className="transition-colors hover:bg-[var(--color-elevated)]/45"
              >
                <td className="px-4 py-3">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/25 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
                      <FileText className="h-3.5 w-3.5" aria-hidden="true" />
                    </div>
                    <span
                      title={doc.filename}
                      className="max-w-[260px] truncate text-xs font-medium text-[var(--color-ink)]"
                    >
                      {doc.filename}
                    </span>
                  </div>
                </td>
                <td className="px-4 py-3 text-xs text-[var(--color-muted)]">
                  {doc.file_size || '—'}
                </td>
                <td className="px-4 py-3 font-mono text-xs text-[var(--color-ink)]">
                  {doc.total_pages ?? '—'}
                </td>
                <td className="px-4 py-3 text-xs text-[var(--color-muted)]">
                  {formatDate(doc.uploaded_at)}
                </td>
                <td className="px-4 py-3">
                  <StatusBadge status={doc.status} />
                </td>
                {onDeleteRequest && (
                  <td className="px-4 py-3 text-right">
                    <button
                      type="button"
                      onClick={() => onDeleteRequest(doc)}
                      aria-label={`Delete ${doc.filename}`}
                      className="rounded-lg p-1.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-error-soft)] hover:text-[var(--color-error-ink)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}
