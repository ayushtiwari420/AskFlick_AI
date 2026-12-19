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
    <section className="rounded-lg border border-[#E9E6DF] bg-white p-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-start gap-3">
          {Icon && (
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[#E9E6DF] bg-[#F8F7F4] text-[#858078]">
              <Icon className="h-4 w-4" aria-hidden="true" />
            </div>
          )}
          <div>
            <h2 className="text-sm font-semibold text-[#24231F]">{title}</h2>
            {description && (
              <p className="mt-0.5 text-xs text-[#858078]">{description}</p>
            )}
          </div>
        </div>

        {status && <StatusBadge status={status} label={statusLabel} />}
      </div>

      {children && (
        <div className="mt-4 border-t border-[#E9E6DF] pt-4">{children}</div>
      )}
    </section>
  )
}
