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
import { SecondaryButton } from '../components/common/Button'
import Card from '../components/common/Card'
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
          'Unable to reach GET /system/health. Verify FastAPI is running and the route is registered.',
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
            'Unable to reach GET /system/health. Verify FastAPI is running and the route is registered.',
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
  const llmService = services?.llm || services?.ollama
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
      status: services?.sqlite?.status || (error ? 'unavailable' : 'planned'),
      statusLabel:
        services?.sqlite?.status ||
        (isInitialLoading ? 'Checking' : error ? 'Unavailable' : 'Not connected'),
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
      status:
        services?.chromadb?.status || (error ? 'unavailable' : 'planned'),
      statusLabel:
        services?.chromadb?.status ||
        (isInitialLoading ? 'Checking' : error ? 'Unavailable' : 'Not connected'),
      meta: services?.chromadb
        ? `Chunks: ${services.chromadb.total_chunks ?? '—'} · Latency: ${formatLatency(services.chromadb.latency_ms)}`
        : 'Latency: —',
    },
    {
      key: 'llm',
      name: 'LLM Service',
      icon: Cpu,
      description:
        llmService?.message || 'Configured language model provider.',
      status: llmService?.status || (error ? 'unavailable' : 'planned'),
      statusLabel:
        llmService?.status ||
        (isInitialLoading ? 'Checking' : error ? 'Unavailable' : 'Not connected'),
      meta: llmService
        ? [
            llmService.provider,
            llmService.model,
            `Latency: ${formatLatency(llmService.latency_ms)}`,
          ]
            .filter(Boolean)
            .join(' · ')
        : 'Latency: —',
    },
    {
      key: 'embedding',
      name: 'Embedding Service',
      icon: Layers,
      description:
        services?.embedding?.message ||
        'Configured embedding model provider for PDF indexing and search.',
      status:
        services?.embedding?.status || (error ? 'unavailable' : 'planned'),
      statusLabel:
        services?.embedding?.status ||
        (isInitialLoading ? 'Checking' : error ? 'Unavailable' : 'Not connected'),
      meta: services?.embedding
        ? [
            services.embedding.provider,
            services.embedding.model,
            `Latency: ${formatLatency(services.embedding.latency_ms)}`,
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
          <SecondaryButton
            size="sm"
            onClick={() => fetchHealth({ isManual: true })}
            disabled={isInitialLoading || isRefreshing}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 text-[var(--color-muted)] ${
                isInitialLoading || isRefreshing ? 'animate-spin' : ''
              }`}
              aria-hidden="true"
            />
            <span>{isRefreshing ? 'Refreshing...' : 'Refresh'}</span>
          </SecondaryButton>
        }
      />

      {/* Overall status summary bar */}
      <Card className="flex flex-wrap items-center justify-between gap-3 px-4 py-3.5">
        <div className="flex items-center gap-3 text-xs">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--color-accent)]/30 bg-[var(--color-accent-soft)] text-[var(--color-accent-secondary)]">
            <Info className="h-4 w-4" aria-hidden="true" />
          </div>
          <div>
            <span className="font-semibold text-[var(--color-ink)]">
              Overall status: {overallLabel}
            </span>
            {health?.last_checked && (
              <span className="ml-2 text-[var(--color-muted)]">
                · Last checked {formatTimestamp(health.last_checked)}
              </span>
            )}
            {overallStatus === 'degraded' && (
              <span className="ml-2 text-[var(--color-warning-ink)]">
                · Document integrity issues detected
              </span>
            )}
          </div>
        </div>

        <div className="flex items-center gap-2">
          {isStale && <StatusBadge status="degraded" label="Stale data" />}
          <StatusBadge
            status={overallStatus || (error ? 'unavailable' : 'planned')}
            label={overallLabel}
          />
        </div>
      </Card>

      {/* Connection / API error banner */}
      {error && (
        <div className="space-y-2.5">
          <ErrorBanner
            title={
              isStale
                ? 'Refresh failed — showing last successful health check'
                : 'Backend health endpoint unavailable'
            }
            message={error}
          />
          <div>
            <SecondaryButton
              size="sm"
              onClick={() => fetchHealth({ isManual: true })}
              disabled={isRefreshing}
            >
              <RefreshCw className="h-3 w-3" aria-hidden="true" />
              <span>Retry</span>
            </SecondaryButton>
          </div>
        </div>
      )}

      {/* System Services */}
      <section className="space-y-3">
        <h2 className="text-xs font-semibold tracking-wider text-[var(--color-muted)] uppercase">
          System Services
        </h2>
        <div className="grid gap-3.5 sm:grid-cols-2">
          {serviceCards.map(
            ({
              key,
              name,
              icon: Icon,
              description,
              status,
              statusLabel,
              meta,
            }) => (
              <Card key={key} className="p-4">
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-3">
                    <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-elevated)] text-[var(--color-accent-secondary)]">
                      <Icon className="h-4 w-4" aria-hidden="true" />
                    </div>
                    <div className="min-w-0">
                      <h3 className="text-sm font-semibold text-[var(--color-ink)]">
                        {name}
                      </h3>
                      <p className="mt-0.5 text-xs text-[var(--color-muted)]">
                        {description}
                      </p>
                    </div>
                  </div>
                  <StatusBadge status={status} label={statusLabel} />
                </div>
                <p className="mt-3.5 border-t border-[var(--color-border)]/80 pt-2.5 font-mono text-[11px] text-[var(--color-muted)]">
                  {meta}
                </p>
              </Card>
            ),
          )}
        </div>
      </section>

      {/* Document Integrity */}
      <section className="space-y-3">
        <h2 className="text-xs font-semibold tracking-wider text-[var(--color-muted)] uppercase">
          Document Integrity
        </h2>
        <div className="grid grid-cols-2 gap-3.5 lg:grid-cols-4">
          {integrityMetrics.map((metric) => (
            <Card key={metric.label} className="px-4 py-4">
              <p className="text-xs text-[var(--color-muted)]">
                {metric.label}
              </p>
              <p className="mt-1.5 font-mono text-xl font-semibold text-[var(--color-ink)]">
                {metric.value}
              </p>
            </Card>
          ))}
        </div>
      </section>

      {/* Storage Overview */}
      <section className="space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-xs font-semibold tracking-wider text-[var(--color-muted)] uppercase">
            Storage
          </h2>
          {storage && (
            <span className="font-mono text-xs text-[var(--color-muted)]">
              Total: {formatBytes(storage.total_storage_size_bytes)}
            </span>
          )}
        </div>
        <div className="grid gap-3.5 md:grid-cols-3">
          {storageComponents.map(({ name, type, icon: Icon, bytes }) => (
            <Card key={name} className="p-4">
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--color-border)] bg-[var(--color-elevated)] text-[var(--color-muted)]">
                    <Icon className="h-4 w-4" aria-hidden="true" />
                  </div>
                  <div>
                    <h3 className="text-xs font-semibold text-[var(--color-ink)]">
                      {name}
                    </h3>
                    <p className="text-[11px] text-[var(--color-muted)]">
                      {type}
                    </p>
                  </div>
                </div>
                <StatusBadge
                  status={health ? 'healthy' : error ? 'unavailable' : 'planned'}
                  label={
                    health
                      ? 'Available'
                      : isInitialLoading
                        ? 'Checking'
                        : 'Unavailable'
                  }
                />
              </div>
              <div className="mt-3.5 flex items-center justify-between border-t border-[var(--color-border)]/80 pt-2.5 text-xs">
                <span className="text-[var(--color-muted)]">Size</span>
                <span className="font-mono font-medium text-[var(--color-ink)]">
                  {isInitialLoading && !health ? '—' : formatBytes(bytes)}
                </span>
              </div>
            </Card>
          ))}
        </div>
      </section>

      {/* Diagnostics Table */}
      <section className="space-y-3">
        <h2 className="text-xs font-semibold tracking-wider text-[var(--color-muted)] uppercase">
          Diagnostics {health ? `(${issues.length})` : ''}
        </h2>
        <Card className="overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-[var(--color-border)] bg-[var(--color-sidebar)]/80 text-[11px] font-semibold tracking-wider text-[var(--color-muted)] uppercase">
                  <th className="px-4 py-3">Component</th>
                  <th className="px-4 py-3">Check</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3">Details</th>
                </tr>
              </thead>
              {issues.length > 0 && (
                <tbody className="divide-y divide-[var(--color-border)]/70">
                  {issues.map((item, idx) => (
                    <tr
                      key={`${item.document_id || 'doc'}-${item.issue || item.check || 'issue'}-${idx}`}
                      className="transition-colors hover:bg-[var(--color-elevated)]/45"
                    >
                      <td className="px-4 py-3 text-xs font-medium text-[var(--color-ink)]">
                        {item.filename ||
                          item.component ||
                          item.document_id ||
                          'Unknown'}
                      </td>
                      <td className="px-4 py-3 text-xs text-[var(--color-muted)]">
                        {String(
                          item.issue || item.check || 'integrity_check',
                        ).replace(/_/g, ' ')}
                      </td>
                      <td className="px-4 py-3">
                        <StatusBadge
                          status={item.status || 'issues_found'}
                          label={item.status || 'Issue'}
                        />
                      </td>
                      <td className="px-4 py-3 text-xs text-[var(--color-muted)]">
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
        </Card>
      </section>
    </div>
  )
}
