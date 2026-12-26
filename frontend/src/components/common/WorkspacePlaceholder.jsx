import Card from './Card'
import StatusBadge from './StatusBadge'

export default function WorkspacePlaceholder({
  icon: Icon,
  title,
  description,
  status = 'planned',
  statusLabel = 'Planned',
}) {
  return (
    <Card as="section" className="p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3.5">
          {Icon && (
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-[var(--color-border)] bg-[var(--color-elevated)] text-[var(--color-accent-secondary)]">
              <Icon className="h-5 w-5" aria-hidden="true" />
            </div>
          )}
          <div className="min-w-0">
            <h2 className="text-sm font-semibold text-[var(--color-ink)]">
              {title}
            </h2>
            {description && (
              <p className="mt-1 max-w-xl text-sm leading-relaxed text-[var(--color-muted)]">
                {description}
              </p>
            )}
          </div>
        </div>
        {status && <StatusBadge status={status} label={statusLabel} />}
      </div>
    </Card>
  )
}
