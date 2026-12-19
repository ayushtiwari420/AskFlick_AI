import { FileText, MoreHorizontal, Trash2 } from 'lucide-react'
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
    <div className="overflow-hidden rounded-lg border border-[#E9E6DF] bg-white">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left text-sm">
          <thead>
            <tr className="border-b border-[#E9E6DF] bg-[#F8F7F4] text-[11px] font-medium tracking-wider text-[#858078] uppercase">
              <th className="px-4 py-2.5">Document</th>
              <th className="px-4 py-2.5">File size</th>
              <th className="px-4 py-2.5">Pages</th>
              <th className="px-4 py-2.5">Uploaded</th>
              <th className="px-4 py-2.5">Status</th>
              <th className="px-4 py-2.5 text-right">Actions</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#E9E6DF]">
            {documents.map((doc) => (
              <tr
                key={doc.document_id}
                className="transition-colors hover:bg-[#F8F7F4]"
              >
                <td className="px-4 py-3">
                  <div className="flex items-center gap-2.5">
                    <FileText
                      className="h-4 w-4 shrink-0 text-[#E87936]"
                      aria-hidden="true"
                    />
                    <span className="max-w-[240px] truncate text-xs font-medium text-[#24231F]">
                      {doc.filename}
                    </span>
                  </div>
                </td>
                <td className="px-4 py-3 text-xs text-[#858078]">
                  {doc.file_size || '—'}
                </td>
                <td className="px-4 py-3 text-xs text-[#24231F]">
                  {doc.total_pages ?? '—'}
                </td>
                <td className="px-4 py-3 text-xs text-[#858078]">
                  {formatDate(doc.uploaded_at)}
                </td>
                <td className="px-4 py-3">
                  <StatusBadge status={doc.status} />
                </td>
                <td className="px-4 py-3 text-right">
                  <div className="inline-flex items-center gap-1">
                    {onDeleteRequest && (
                      <button
                        type="button"
                        onClick={() => onDeleteRequest(doc)}
                        aria-label={`Delete ${doc.filename}`}
                        className="rounded-md p-1.5 text-[#858078] transition-colors hover:bg-red-50 hover:text-red-600"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    )}
                    <button
                      type="button"
                      aria-label={`Actions for ${doc.filename}`}
                      className="rounded-md p-1.5 text-[#858078] transition-colors hover:bg-[#F0EEE9] hover:text-[#24231F]"
                    >
                      <MoreHorizontal className="h-3.5 w-3.5" aria-hidden="true" />
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
