import { AlertCircle } from 'lucide-react'

export default function ErrorBanner({ title = 'Request failed', message }) {
  if (!message) return null

  return (
    <div
      role="alert"
      className="flex items-start gap-2.5 rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-900"
    >
      <AlertCircle
        className="mt-0.5 h-4 w-4 shrink-0 text-red-600"
        aria-hidden="true"
      />
      <div className="min-w-0">
        <p className="font-medium">{title}</p>
        <p className="mt-0.5 text-red-800">{message}</p>
      </div>
    </div>
  )
}
