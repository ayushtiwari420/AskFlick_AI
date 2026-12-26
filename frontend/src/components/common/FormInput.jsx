const BASE_FIELD_CLASSES =
  'w-full rounded-lg border border-[var(--color-border)] bg-[var(--color-canvas)]/70 px-3 py-2 text-sm text-[var(--color-ink)] placeholder:text-[var(--color-muted)]/70 transition-colors focus:border-[var(--color-accent)] focus:bg-[var(--color-elevated)]/60 focus:outline-none disabled:cursor-not-allowed disabled:opacity-55'

export function FormInput({
  id,
  label,
  hint,
  error,
  className = '',
  ...props
}) {
  return (
    <div className="space-y-1.5">
      {label && (
        <label
          htmlFor={id}
          className="block text-xs font-medium text-[var(--color-ink)]"
        >
          {label}
        </label>
      )}
      <input
        id={id}
        className={`${BASE_FIELD_CLASSES} ${error ? 'border-[var(--color-error)]/70' : ''} ${className}`}
        {...props}
      />
      {error && (
        <p className="text-[11px] text-[var(--color-error-ink)]">{error}</p>
      )}
      {!error && hint && (
        <p className="text-[11px] text-[var(--color-muted)]">{hint}</p>
      )}
    </div>
  )
}

export function FormTextarea({
  id,
  label,
  hint,
  error,
  className = '',
  ...props
}) {
  return (
    <div className="space-y-1.5">
      {label && (
        <label
          htmlFor={id}
          className="block text-xs font-medium text-[var(--color-ink)]"
        >
          {label}
        </label>
      )}
      <textarea
        id={id}
        className={`${BASE_FIELD_CLASSES} resize-y ${error ? 'border-[var(--color-error)]/70' : ''} ${className}`}
        {...props}
      />
      {error && (
        <p className="text-[11px] text-[var(--color-error-ink)]">{error}</p>
      )}
      {!error && hint && (
        <p className="text-[11px] text-[var(--color-muted)]">{hint}</p>
      )}
    </div>
  )
}

export function FormSelect({
  id,
  label,
  hint,
  children,
  className = '',
  ...props
}) {
  return (
    <div className="space-y-1.5">
      {label && (
        <label
          htmlFor={id}
          className="block text-xs font-medium text-[var(--color-ink)]"
        >
          {label}
        </label>
      )}
      <select
        id={id}
        className={`${BASE_FIELD_CLASSES} ${className}`}
        {...props}
      >
        {children}
      </select>
      {hint && (
        <p className="text-[11px] text-[var(--color-muted)]">{hint}</p>
      )}
    </div>
  )
}

export default FormInput
