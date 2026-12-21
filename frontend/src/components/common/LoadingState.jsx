import { Loader2 } from 'lucide-react'

export default function LoadingState({
  label = 'Loading...',
  description,
  className = '',
}) {
  return (
    <div
      className={`flex flex-col items-center justify-center rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)]/70 px-6 py-10 text-center ${className}`}
    >
      <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-xl border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
        <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
      </div>
      <p className="text-sm font-medium text-[var(--color-ink)]">{label}</p>
      {description && (
        <p className="mt-1 max-w-sm text-xs text-[var(--color-muted)]">
          {description}
        </p>
      )}
    </div>
  )
}
