import { AlertCircle } from 'lucide-react'

export default function ErrorBanner({ title = 'Request failed', message }) {
  if (!message) return null

  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-xl border border-[var(--color-error)]/35 bg-[var(--color-error-soft)] px-4 py-3 text-xs text-[var(--color-error-ink)]"
    >
      <AlertCircle
        className="mt-0.5 h-4 w-4 shrink-0 text-[var(--color-error)]"
        aria-hidden="true"
      />
      <div className="min-w-0">
        <p className="font-semibold text-[var(--color-ink)]">{title}</p>
        <p className="mt-0.5 leading-relaxed text-[var(--color-error-ink)]">
          {message}
        </p>
      </div>
    </div>
  )
}
