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
      <p className="mt-2 px-2 text-xs text-[var(--color-muted)]">
        Loading conversations...
      </p>
    )
  }

  if (error && conversations.length === 0) {
    return (
      <div className="mx-1.5 mt-1.5 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface)]/70 px-2.5 py-2 text-xs">
        <p className="font-medium text-[var(--color-ink)]">
          History unavailable
        </p>
        <p className="mt-0.5 text-[11px] leading-snug text-[var(--color-muted)]">
          Could not reach the backend server.
        </p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="mt-2 inline-flex items-center gap-1.5 rounded-md bg-[var(--color-elevated)] px-2 py-1 text-[11px] font-medium text-[var(--color-accent-secondary)] transition-colors hover:bg-[var(--color-accent-soft)] hover:text-[var(--color-ink)] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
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
      <p className="mt-2 px-2 text-xs text-[var(--color-muted)]/75">
        No recent conversations.
      </p>
    )
  }

  const displayError = localError || actionError

  return (
    <>
      {displayError && (
        <p className="mt-1.5 px-2 text-[11px] text-[var(--color-error-ink)]">
          {displayError}
        </p>
      )}

      <ul className="mt-1.5 space-y-0.5">
        {conversations.map((conv) => {
          const isActive = conv.id === activeId
          const isEditing = editingId === conv.id

          if (isEditing) {
            return (
              <li key={conv.id} className="px-1 py-0.5">
                <div className="flex items-center gap-1 rounded-lg border border-[var(--color-accent)] bg-[var(--color-surface)] px-2 py-1">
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
                    className="min-w-0 flex-1 bg-transparent text-xs text-[var(--color-ink)] focus:outline-none"
                  />
                  <button
                    type="button"
                    onClick={() => submitRename(conv.id)}
                    disabled={isRenaming}
                    aria-label="Save title"
                    className="rounded p-0.5 text-[var(--color-success-ink)] hover:bg-[var(--color-success-soft)]"
                  >
                    <Check className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                  <button
                    type="button"
                    onClick={cancelRename}
                    disabled={isRenaming}
                    aria-label="Cancel rename"
                    className="rounded p-0.5 text-[var(--color-muted)] hover:bg-[var(--color-elevated)]"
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
              className={`group flex items-center gap-1 rounded-lg pr-1 transition-colors ${
                isActive
                  ? 'bg-[var(--color-accent-soft)] text-[var(--color-ink)]'
                  : 'text-[var(--color-muted)] hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]'
              }`}
            >
              <button
                type="button"
                onClick={() => onSelect(conv.id)}
                className="flex min-w-0 flex-1 items-center gap-2 px-2 py-1.5 text-left text-xs focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--color-accent)]"
              >
                <MessageSquare
                  className={`h-3.5 w-3.5 shrink-0 ${
                    isActive
                      ? 'text-[var(--color-accent-secondary)]'
                      : 'text-[var(--color-muted)]'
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
                  className="rounded p-1 text-[var(--color-muted)] hover:bg-[var(--color-surface)] hover:text-[var(--color-ink)]"
                >
                  <Pencil className="h-3 w-3" aria-hidden="true" />
                </button>
                <button
                  type="button"
                  onClick={() => setConvToDelete(conv)}
                  aria-label={`Delete ${conv.title}`}
                  title="Delete"
                  className="rounded p-1 text-[var(--color-muted)] hover:bg-[var(--color-error-soft)] hover:text-[var(--color-error-ink)]"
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
              className="inline-flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-medium text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)] disabled:opacity-60"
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
              className="inline-flex w-full items-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-medium text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)]/70 hover:text-[var(--color-ink)]"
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
