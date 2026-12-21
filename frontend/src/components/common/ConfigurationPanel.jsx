import Card from './Card'
import StatusBadge from './StatusBadge'

export default function ConfigurationPanel({
  icon: Icon,
  title,
  description,
  status,
  statusLabel,
  children,
}) {
  return (
    <Card as="section" className="p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          {Icon && (
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-elevated)] text-[var(--color-accent-secondary)]">
              <Icon className="h-4 w-4" aria-hidden="true" />
            </div>
          )}
          <div>
            <h2 className="text-sm font-semibold text-[var(--color-ink)]">
              {title}
            </h2>
            {description && (
              <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                {description}
              </p>
            )}
          </div>
        </div>

        {status && <StatusBadge status={status} label={statusLabel} />}
      </div>

      {children && (
        <div className="mt-4 border-t border-[var(--color-border)]/80 pt-4">
          {children}
        </div>
      )}
    </Card>
  )
}
