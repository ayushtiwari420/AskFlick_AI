const VARIANT_CLASSES = {
  surface:
    'border-[var(--color-border)] bg-[var(--color-surface)]/95 shadow-sm shadow-black/20',
  elevated:
    'border-[var(--color-border)] bg-[var(--color-elevated)]/95 shadow-md shadow-black/25',
  glass:
    'border-[var(--color-border)]/85 knovyra-surface shadow-md shadow-black/25',
}

export default function Card({
  children,
  variant = 'surface',
  className = '',
  as: Component = 'div',
  ...props
}) {
  return (
    <Component
      className={`rounded-xl border ${VARIANT_CLASSES[variant] || VARIANT_CLASSES.surface} ${className}`}
      {...props}
    >
      {children}
    </Component>
  )
}
