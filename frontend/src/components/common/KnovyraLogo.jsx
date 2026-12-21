export default function KnovyraLogo({ size = 'sm' }) {
  const dims = size === 'lg' ? 'h-12 w-12 rounded-xl' : 'h-8 w-8 rounded-lg'
  const svgDims = size === 'lg' ? 'h-7 w-7' : 'h-5 w-5'

  return (
    <div
      className={`relative flex shrink-0 items-center justify-center border border-[var(--color-accent-secondary)]/35 bg-gradient-to-br from-[#7568E8] to-[#4A3EC4] shadow-sm shadow-[#7568E8]/25 ${dims}`}
    >
      <svg
        viewBox="0 0 24 24"
        fill="none"
        className={svgDims}
        aria-hidden="true"
      >
        <path
          d="M7 5V19M7 12.5L17 5M10.5 9.8L17 19"
          stroke="#F3F4FC"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="7" cy="5" r="1.8" fill="#F3F4FC" />
        <circle cx="7" cy="19" r="1.8" fill="#F3F4FC" />
        <circle cx="7" cy="12.5" r="1.5" fill="#A69AFF" />
        <circle cx="17" cy="5" r="1.8" fill="#A69AFF" />
        <circle cx="17" cy="19" r="1.8" fill="#F3F4FC" />
      </svg>
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 rounded-[inherit] ring-1 ring-inset ring-white/15"
      />
    </div>
  )
}
