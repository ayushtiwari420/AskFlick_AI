const STYLES = {
  indexed: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  healthy: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  active: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  processing: 'border-[#E87936]/30 bg-[#FCEBDD] text-[#CF6429]',
  uploading: 'border-[#E87936]/30 bg-[#FCEBDD] text-[#CF6429]',
  deleting: 'border-amber-200 bg-amber-50 text-amber-800',
  degraded: 'border-amber-200 bg-amber-50 text-amber-800',
  failed: 'border-red-200 bg-red-50 text-red-800',
  issues_found: 'border-red-200 bg-red-50 text-red-800',
  issues_detected: 'border-red-200 bg-red-50 text-red-800',
  unhealthy: 'border-red-200 bg-red-50 text-red-800',
  unavailable: 'border-red-200 bg-red-50 text-red-800',
  planned: 'border-[#E9E6DF] bg-[#F8F7F4] text-[#858078]',
}

export default function StatusBadge({ status, label }) {
  const key = String(status || 'planned').toLowerCase()
  const style = STYLES[key] || STYLES.planned
  const display = label || String(status || 'unknown').replace(/_/g, ' ')

  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[11px] font-medium capitalize ${style}`}
    >
      {display}
    </span>
  )
}
