import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  FolderOpen,
  HardDrive,
  Info,
  Layers,
  RefreshCw,
  Server,
} from 'lucide-react'
import EmptyState from '../components/common/EmptyState'
import ErrorBanner from '../components/common/ErrorBanner'
import PageHeader from '../components/common/PageHeader'
import StatusBadge from '../components/common/StatusBadge'
import { getSystemHealth } from '../services/systemHealthService'

const POLL_INTERVAL_MS = 30000

const OVERALL_STATUS_LABELS = {
  healthy: 'Healthy',
  degraded: 'Degraded',
  unhealthy: 'Unhealthy',
}

function formatTimestamp(value) {
  if (!value) return '—'
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return String(value)
  return date.toLocaleString()
}

function formatBytes(bytes) {
  if (typeof bytes !== 'number' || Number.isNaN(bytes) || bytes < 0) {
    return 'Not available'
  }
  if (bytes < 1024) return `${bytes} B`
  const units = ['KB', 'MB', 'GB', 'TB']
  let value = bytes / 1024
  let unitIndex = 0
  while (value >= 1024 && unitIndex < units.length - 1) {
    value /= 1024
    unitIndex += 1
  }
  return `${value.toFixed(value >= 100 ? 0 : 2)} ${units[unitIndex]}`
}

function formatLatency(ms) {
  if (typeof ms !== 'number' || Number.isNaN(ms)) return '—'
  return `${ms.toFixed(ms < 10 ? 1 : 0)} ms`
}

export default function SystemHealth() {
  const [health, setHealth] = useState(null)
  const [isInitialLoading, setIsInitialLoading] = useState(true)
  const [isRefreshing, setIsRefreshing] = useState(false)
  const [error, setError] = useState('')
  const [isStale, setIsStale] = useState(false)

  const inFlightRef = useRef(false)
  const requestSeqRef = useRef(0)
  const mountedRef = useRef(true)

  const fetchHealth = useCallback(async ({ isManual = false } = {}) => {
    if (inFlightRef.current) return

    inFlightRef.current = true
    const reqId = ++requestSeqRef.current
    if (isManual) {
      setIsRefreshing(true)
    } else {
      setIsRefreshing((prev) => prev)
    }

    try {
      const data = await getSystemHealth()
      if (!mountedRef.current || reqId !== requestSeqRef.current) return
      setHealth(data)
      setError('')
      setIsStale(false)
    } catch (err) {
      if (!mountedRef.current || reqId !== requestSeqRef.current) return
      setError(
        err.message ||
          'Unable to reach the backend health endpoint. Verify FastAPI is running.',
      )
      setHealth((prev) => {
        if (prev) setIsStale(true)
        return prev
      })
    } finally {
      inFlightRef.current = false
      if (mountedRef.current && reqId === requestSeqRef.current) {
        setIsInitialLoading(false)
        setIsRefreshing(false)
      }
    }
  }, [])

  useEffect(() => {
    mountedRef.current = true
    const reqId = ++requestSeqRef.current
    inFlightRef.current = true

    getSystemHealth()
      .then((data) => {
        if (!mountedRef.current || reqId !== requestSeqRef.current) return
        setHealth(data)
        setError('')
        setIsStale(false)
      })
      .catch((err) => {
        if (!mountedRef.current || reqId !== requestSeqRef.current) return
        setError(
          err.message ||
            'Unable to reach the backend health endpoint. Verify FastAPI is running.',
        )
        setHealth((prev) => {
          if (prev) setIsStale(true)
          return prev
        })
      })
      .finally(() => {
        inFlightRef.current = false
        if (mountedRef.current && reqId === requestSeqRef.current) {
          setIsInitialLoading(false)
        }
      })

    const intervalId = setInterval(() => {
      fetchHealth()
    }, POLL_INTERVAL_MS)

    return () => {
      mountedRef.current = false
      clearInterval(intervalId)
    }
  }, [fetchHealth])

  const services = health?.services
  const integrity = health?.document_integrity
  const storage = health?.storage
  const issues = Array.isArray(integrity?.issues) ? integrity.issues : []

  const overallStatus = health?.status?.toLowerCase()
  const overallLabel = overallStatus
    ? OVERALL_STATUS_LABELS[overallStatus] || overallStatus
    : isInitialLoading
      ? 'Checking...'
      : 'Unavailable'

  const backendServiceStatus = health
    ? 'healthy'
    : error
      ? 'unavailable'
      : 'planned'

  const serviceCards = [
    {
      key: 'backend',
      name: 'Backend API',
      icon: Server,
      description: 'FastAPI application server and REST endpoints.',
      status: backendServiceStatus,
      statusLabel: health
        ? 'Healthy'
        : error
          ? 'Unavailable'
          : isInitialLoading
            ? 'Checking'
            : 'Not connected',
      meta: health
        ? `Last checked: ${formatTimestamp(health.last_checked)}`
        : 'Last checked: —',
    },
    {
      key: 'sqlite',
      name: 'SQLite Registry',
      icon: Database,
      description:
        services?.sqlite?.message ||
        'Document metadata and ingestion status store.',
      status: services?.sqlite?.status || 'planned',
      statusLabel: services?.sqlite?.status || (isInitialLoading ? 'Checking' : 'Not connected'),
      meta: services?.sqlite
        ? `Latency: ${formatLatency(services.sqlite.latency_ms)}`
        : 'Latency: —',
    },
    {
      key: 'chromadb',
      name: 'ChromaDB Vector Store',
      icon: Layers,
      description:
        services?.chromadb?.message ||
        'Vector index for semantic chunk retrieval.',
      status: services?.chromadb?.status || 'planned',
      statusLabel: services?.chromadb?.status || (isInitialLoading ? 'Checking' : 'Not connected'),
      meta: services?.chromadb
        ? `Chunks: ${services.chromadb.total_chunks ?? '—'} · Latency: ${formatLatency(services.chromadb.latency_ms)}`
        : 'Latency: —',
    },
    {
      key: 'ollama',
      name: 'LLM Service',
      icon: Cpu,
      description:
        services?.ollama?.message || 'Local Ollama language model runtime.',
      status: services?.ollama?.status || 'planned',
      statusLabel: services?.ollama?.status || (isInitialLoading ? 'Checking' : 'Not connected'),
      meta: services?.ollama
        ? [
            services.ollama.provider,
            services.ollama.model,
            `Latency: ${formatLatency(services.ollama.latency_ms)}`,
          ]
            .filter(Boolean)
            .join(' · ')
        : 'Latency: —',
    },
  ]

  const integrityMetrics = [
    {
      label: 'Total documents',
      value: isInitialLoading && !health ? '—' : (integrity?.total_documents ?? '--'),
    },
    {
      label: 'Indexed documents',
      value: isInitialLoading && !health ? '—' : (integrity?.indexed_documents ?? '--'),
    },
    {
      label: 'Failed documents',
      value: isInitialLoading && !health ? '—' : (integrity?.failed_documents ?? '--'),
    },
    {
      label: 'Integrity issues',
      value: isInitialLoading && !health ? '—' : (integrity?.integrity_issues ?? '--'),
    },
  ]

  const storageComponents = [
    {
      name: 'PDF File Storage',
      type: 'Local filesystem',
      icon: FolderOpen,
      bytes: storage?.pdf_storage_size_bytes,
    },
    {
      name: 'SQLite Database',
      type: 'Relational metadata',
      icon: Database,
      bytes: storage?.sqlite_size_bytes,
    },
    {
      name: 'ChromaDB Vector Storage',
      type: 'Vector index',
      icon: HardDrive,
      bytes: storage?.chromadb_size_bytes,
    },
  ]

  return (
    <div className="space-y-6">
      <PageHeader
        title="System Health"
        description="Monitor application services, document integrity, and storage components."
        actions={
          <button
            type="button"
            onClick={() => fetchHealth({ isManual: true })}
            disabled={isInitialLoading || isRefreshing}
            className="inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-white px-3 py-1.5 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] disabled:opacity-60 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-[#858078] ${
                isInitialLoading || isRefreshing ? 'animate-spin' : ''
              }`}
              aria-hidden="true"
            />
            <span>{isRefreshing ? 'Refreshing...' : 'Refresh'}</span>
          </button>
        }
      />

      {/* Overall status summary bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#E9E6DF] bg-white px-4 py-3">
        <div className="flex items-center gap-2.5 text-xs">
          <Info
            className="h-4 w-4 shrink-0 text-[#E87936]"
            aria-hidden="true"
          />
          <div>
            <span className="font-medium text-[#24231F]">
              Overall status: {overallLabel}
            </span>
            {health?.last_checked && (
              <span className="ml-2 text-[#858078]">
                · Last checked {formatTimestamp(health.last_checked)}
              </span>
            )}
            {overallStatus === 'degraded' && (
              <span className="ml-2 text-amber-700">
                · Document integrity issues detected
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {isStale && (
            <StatusBadge status="degraded" label="Stale data" />
          )}
          <StatusBadge
            status={overallStatus || (error ? 'unavailable' : 'planned')}
            label={overallLabel}
          />
        </div>
      </div>

      {/* Connection / API error banner */}
      {error && (
        <div className="space-y-2">
          <ErrorBanner
            title={
              isStale
                ? 'Refresh failed — showing last successful health check'
                : 'Backend health check unavailable'
            }
            message={error}
          />
          <div>
            <button
              type="button"
              onClick={() => fetchHealth({ isManual: true })}
              disabled={isRefreshing}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-white px-3 py-1.5 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] disabled:opacity-50"
            >
              <RefreshCw className="h-3 w-3" aria-hidden="true" />
              <span>Retry</span>
            </button>
          </div>
        </div>
      )}

      {/* System Services */}
      <section className="space-y-3">
        <h2 className="text-xs font-medium tracking-wider text-[#858078] uppercase">
          System Services
        </h2>
        <div className="grid gap-3 sm:grid-cols-2">
          {serviceCards.map(
            ({ key, name, icon: Icon, description, status, statusLabel, meta }) => (
              <div
                key={key}
                className="rounded-lg border border-[#E9E6DF] bg-white p-4"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-3">
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[#E9E6DF] bg-[#F8F7F4] text-[#858078]">
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <h3 className="text-sm font-medium text-[#24231F]">
                        {name}
                      </h3>
                      <p className="mt-0.5 text-xs text-[#858078]">
                        {description}
                      </p>
                    </div>
                  </div>
                  <StatusBadge status={status} label={statusLabel} />
                </div>
                <p className="mt-3 border-t border-[#E9E6DF] pt-2.5 text-[11px] text-[#858078]">
                  {meta}
                </p>
              </div>
            ),
          )}
        </div>
      </section>

      {/* Document Integrity */}
      <section className="space-y-3">
        <h2 className="text-xs font-medium tracking-wider text-[#858078] uppercase">
          Document Integrity
        </h2>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          {integrityMetrics.map((metric) => (
            <div
              key={metric.label}
              className="rounded-lg border border-[#E9E6DF] bg-white px-4 py-3.5"
            >
              <p className="text-xs text-[#858078]">{metric.label}</p>
              <p className="mt-1 text-lg font-semibold text-[#24231F]">
                {metric.value}
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Storage Overview */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-medium tracking-wider text-[#858078] uppercase">
            Storage
          </h2>
          {storage && (
            <span className="text-xs text-[#858078]">
              Total: {formatBytes(storage.total_storage_size_bytes)}
            </span>
          )}
        </div>
        <div className="grid gap-3 md:grid-cols-3">
          {storageComponents.map(({ name, type, icon: Icon, bytes }) => (
            <div
              key={name}
              className="rounded-lg border border-[#E9E6DF] bg-white p-4"
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <Icon
                    className="h-4 w-4 shrink-0 text-[#858078]"
                    aria-hidden="true"
                  />
                  <div>
                    <h3 className="text-xs font-semibold text-[#24231F]">
                      {name}
                    </h3>
                    <p className="text-[11px] text-[#858078]">{type}</p>
                  </div>
                </div>
                <StatusBadge
                  status={health ? 'healthy' : error ? 'unavailable' : 'planned'}
                  label={
                    health
                      ? 'Available'
                      : isInitialLoading
                        ? 'Checking'
                        : 'Not connected'
                  }
                />
              </div>
              <div className="mt-3 flex items-center justify-between border-t border-[#E9E6DF] pt-2.5 text-xs">
                <span className="text-[#858078]">Size</span>
                <span className="font-medium text-[#24231F]">
                  {isInitialLoading && !health ? '—' : formatBytes(bytes)}
                </span>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Diagnostics Table */}
      <section className="space-y-3">
        <h2 className="text-xs font-medium tracking-wider text-[#858078] uppercase">
          Diagnostics {health ? `(${issues.length})` : ''}
        </h2>
        <div className="overflow-hidden rounded-lg border border-[#E9E6DF] bg-white">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-[#E9E6DF] bg-[#F8F7F4] text-[11px] font-medium tracking-wider text-[#858078] uppercase">
                  <th className="px-4 py-2.5">Component</th>
                  <th className="px-4 py-2.5">Check</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5">Details</th>
                </tr>
              </thead>
              {issues.length > 0 && (
                <tbody className="divide-y divide-[#E9E6DF]">
                  {issues.map((item, idx) => (
                    <tr
                      key={`${item.document_id || 'doc'}-${item.issue || item.check || 'issue'}-${idx}`}
                      className="transition-colors hover:bg-[#F8F7F4]"
                    >
                      <td className="px-4 py-3 text-xs font-medium text-[#24231F]">
                        {item.filename || item.component || item.document_id || 'Unknown'}
                      </td>
                      <td className="px-4 py-3 text-xs text-[#858078]">
                        {String(item.issue || item.check || 'integrity_check').replace(/_/g, ' ')}
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge
                          status={item.status || 'issues_found'}
                          label={item.status || 'Issue'}
                        />
                      </td>
                      <td className="px-4 py-3 text-xs text-[#858078]">
                        {item.message || item.details || '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              )}
            </table>
          </div>

          {issues.length === 0 && (
            <div className="p-4">
              {isInitialLoading && !health ? (
                <EmptyState
                  icon={Activity}
                  title="Running diagnostics..."
                  description="Checking SQLite, PDF storage, and ChromaDB consistency."
                />
              ) : health ? (
                <EmptyState
                  icon={CheckCircle2}
                  title="No integrity issues detected"
                  description="All registered documents, PDF files, and vector chunks are synchronized."
                />
              ) : (
                <EmptyState
                  icon={Activity}
                  title="No diagnostics available"
                  description="Diagnostics will appear here once the backend health endpoint responds."
                />
              )}
            </div>
          )}
        </div>
      </section>
    </div>
  )
}
