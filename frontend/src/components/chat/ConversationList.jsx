import { useState } from 'react'
import {
  Check,
  ChevronDown,
  ChevronUp,
  Loader2,
  MessageSquare,
  Pencil,
  RefreshCw,
  Trash2,
  X,
} from 'lucide-react'
import ConfirmationDialog from '../common/ConfirmationDialog'

export default function ConversationList({
  conversations = [],
  activeId,
  loading = false,
  loadingMore = false,
  canShowMore = false,
  canShowLess = false,
  error = '',
  actionError = '',
  onRetry,
  onSelect,
  onRename,
  onDelete,
  onShowMore,
  onShowLess,
}) {
  const [editingId, setEditingId] = useState(null)
  const [draftTitle, setDraftTitle] = useState('')
  const [isRenaming, setIsRenaming] = useState(false)
  const [localError, setLocalError] = useState('')

  const [convToDelete, setConvToDelete] = useState(null)
  const [isDeleting, setIsDeleting] = useState(false)

  const startRename = (conv) => {
    setLocalError('')
    setEditingId(conv.id)
    setDraftTitle(conv.title)
  }

  const cancelRename = () => {
    setEditingId(null)
    setDraftTitle('')
    setLocalError('')
  }

  const submitRename = async (convId) => {
    const trimmed = draftTitle.trim()
    if (!trimmed) {
      setLocalError('Title cannot be empty.')
      return
    }
    setLocalError('')
    setIsRenaming(true)
    const ok = await onRename?.(convId, trimmed)
    setIsRenaming(false)
    if (ok) {
      setEditingId(null)
      setDraftTitle('')
    }
  }

  const handleConfirmDelete = async () => {
    if (!convToDelete) return
    setIsDeleting(true)
    const ok = await onDelete?.(convToDelete.id)
    setIsDeleting(false)
    if (ok) {
      setConvToDelete(null)
    }
  }

  if (loading && conversations.length === 0) {
    return (
      <p className="mt-1.5 text-[12px] text-[#858078]">
        Loading conversations...
      </p>
    )
  }

  if (error && conversations.length === 0) {
    return (
      <div className="mt-1.5 space-y-1.5 text-[12px]">
        <p className="text-red-700">{error}</p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-[#24231F] hover:underline"
          >
            <RefreshCw className="h-3 w-3" aria-hidden="true" />
            <span>Retry</span>
          </button>
        )}
      </div>
    )
  }

  if (conversations.length === 0) {
    return (
      <p className="mt-1.5 text-[12px] text-[#858078]/80">
        No recent conversations.
      </p>
    )
  }

  const displayError = localError || actionError

  return (
    <>
      {displayError && (
        <p className="mt-1.5 text-[11px] text-red-700">{displayError}</p>
      )}

      <ul className="mt-1.5 space-y-0.5">
        {conversations.map((conv) => {
          const isActive = conv.id === activeId
          const isEditing = editingId === conv.id

          if (isEditing) {
            return (
              <li key={conv.id} className="px-1 py-0.5">
                <div className="flex items-center gap-1 rounded-md border border-[#E87936] bg-white px-1.5 py-1">
                  <input
                    type="text"
                    value={draftTitle}
                    onChange={(e) => setDraftTitle(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault()
                        submitRename(conv.id)
                      } else if (e.key === 'Escape') {
                        cancelRename()
                      }
                    }}
                    disabled={isRenaming}
                    autoFocus
                    aria-label="Conversation title"
                    className="min-w-0 flex-1 bg-transparent text-[12px] text-[#24231F] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => submitRename(conv.id)}
                    disabled={isRenaming}
                    aria-label="Save title"
                    className="rounded p-0.5 text-emerald-700 hover:bg-emerald-50"
                  >
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={cancelRename}
                    disabled={isRenaming}
                    aria-label="Cancel rename"
                    className="rounded p-0.5 text-[#858078] hover:bg-[#F0EEE9]"
                  >
                    <X className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              </li>
            )
          }

          return (
            <li
              key={conv.id}
              className={`group flex items-center gap-1 rounded-md pr-1 transition-colors ${
                isActive
                  ? 'bg-[#FCEBDD] text-[#24231F]'
                  : 'text-[#858078] hover:bg-[#E9E6DF]/60 hover:text-[#24231F]'
              }`}
            >
              <button
                type="button"
                onClick={() => onSelect(conv.id)}
                className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left text-[12px] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
              >
                <MessageSquare
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isActive ? 'text-[#E87936]' : 'text-[#858078]'
                  }`}
                  aria-hidden="true"
                />
                <span
                  className={`truncate ${isActive ? 'font-medium' : 'font-normal'}`}
                >
                  {conv.title}
                </span>
              </button>

              <div className="flex shrink-0 items-center opacity-0 transition-opacity group-focus-within:opacity-100 group-hover:opacity-100">
                <button
                  type="button"
                  onClick={() => startRename(conv)}
                  aria-label={`Rename ${conv.title}`}
                  title="Rename"
                  className="rounded p-1 text-[#858078] hover:bg-white/70 hover:text-[#24231F]"
                >
                  <Pencil className="h-3 w-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => setConvToDelete(conv)}
                  aria-label={`Delete ${conv.title}`}
                  title="Delete"
                  className="rounded p-1 text-[#858078] hover:bg-red-50 hover:text-red-600"
                >
                  <Trash2 className="h-3 w-3" aria-hidden="true" />
                </button>
              </div>
            </li>
          )
        })}
      </ul>

      {(canShowMore || canShowLess) && (
        <div className="mt-1.5">
          {canShowMore ? (
            <button
              type="button"
              onClick={onShowMore}
              disabled={loadingMore}
              className="inline-flex w-full items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium text-[#858078] transition-colors hover:bg-[#E9E6DF]/60 hover:text-[#24231F] disabled:opacity-60"
            >
              {loadingMore ? (
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
              ) : (
                <ChevronDown className="h-3 w-3" aria-hidden="true" />
              )}
              <span>{loadingMore ? 'Loading...' : 'Show more'}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={onShowLess}
              className="inline-flex w-full items-center gap-1.5 rounded-md px-2 py-1 text-[11px] font-medium text-[#858078] transition-colors hover:bg-[#E9E6DF]/60 hover:text-[#24231F]"
            >
              <ChevronUp className="h-3 w-3" aria-hidden="true" />
              <span>Show less</span>
            </button>
          )}
        </div>
      )}

      <ConfirmationDialog
        open={Boolean(convToDelete)}
        title="Delete conversation?"
        description={
          convToDelete
            ? `This will permanently delete "${convToDelete.title}" and all of its stored messages.`
            : ''
        }
        confirmLabel="Delete"
        isConfirming={isDeleting}
        onConfirm={handleConfirmDelete}
        onCancel={() => {
          if (!isDeleting) setConvToDelete(null)
        }}
      />
    </>
  )
}
