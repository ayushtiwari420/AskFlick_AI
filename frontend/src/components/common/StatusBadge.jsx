const STYLES = {
  indexed:
    'border-[var(--color-success)]/30 bg-[var(--color-success-soft)] text-[var(--color-success-ink)]',
  healthy:
    'border-[var(--color-success)]/30 bg-[var(--color-success-soft)] text-[var(--color-success-ink)]',
  active:
    'border-[var(--color-success)]/30 bg-[var(--color-success-soft)] text-[var(--color-success-ink)]',
  processing:
    'border-[var(--color-accent)]/35 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]',
  uploading:
    'border-[var(--color-accent)]/35 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]',
  deleting:
    'border-[var(--color-warning)]/35 bg-[var(--color-warning-soft)] text-[var(--color-warning-ink)]',
  degraded:
    'border-[var(--color-warning)]/35 bg-[var(--color-warning-soft)] text-[var(--color-warning-ink)]',
  failed:
    'border-[var(--color-error)]/35 bg-[var(--color-error-soft)] text-[var(--color-error-ink)]',
  issues_found:
    'border-[var(--color-error)]/35 bg-[var(--color-error-soft)] text-[var(--color-error-ink)]',
  issues_detected:
    'border-[var(--color-error)]/35 bg-[var(--color-error-soft)] text-[var(--color-error-ink)]',
  unhealthy:
    'border-[var(--color-error)]/35 bg-[var(--color-error-soft)] text-[var(--color-error-ink)]',
  unavailable:
    'border-[var(--color-unavailable)]/35 bg-[var(--color-unavailable-soft)] text-[var(--color-unavailable-ink)]',
  planned:
    'border-[var(--color-border)] bg-[var(--color-elevated)]/70 text-[var(--color-muted)]',
}

export default function StatusBadge({ status, label }) {
  const key = String(status || 'planned').toLowerCase()
  const style = STYLES[key] || STYLES.planned
  const display = label || String(status || 'unknown').replace(/_/g, ' ')

  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium capitalize ${style}`}
    >
      {display}
    </span>
  )
}
