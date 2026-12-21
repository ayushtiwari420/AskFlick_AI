import { Cloud, Cpu, Server } from 'lucide-react'
import ConfigurationPanel from '../components/common/ConfigurationPanel'
import PageHeader from '../components/common/PageHeader'

export default function Models() {
  return (
    <div className="space-y-6">
      <PageHeader
        title="Models"
        description="Inspect active local inference models and planned provider integrations."
      />

      <div className="space-y-4">
        <ConfigurationPanel
          icon={Cpu}
          title="Ollama (Local Runtime)"
          description="Currently active inference provider configured in the FastAPI backend."
          status="active"
          statusLabel="Active"
        >
          <dl className="grid gap-4 text-xs sm:grid-cols-3">
            <div>
              <dt className="text-[var(--color-muted)]">Active Model</dt>
              <dd className="mt-1 font-mono font-medium text-[var(--color-ink)]">
                qwen3:4b
              </dd>
            </div>
            <div>
              <dt className="text-[var(--color-muted)]">Deployment</dt>
              <dd className="mt-1 font-medium text-[var(--color-ink)]">
                Local Ollama
              </dd>
            </div>
            <div>
              <dt className="text-[var(--color-muted)]">Model Switching</dt>
              <dd className="mt-1 text-[var(--color-muted)]">
                Managed in backend configuration
              </dd>
            </div>
          </dl>
        </ConfigurationPanel>

        <ConfigurationPanel
          icon={Server}
          title="OpenAI-Compatible APIs"
          description="Connect self-hosted vLLM, LM Studio, or OpenAI-compatible endpoints."
          status="planned"
          statusLabel="Planned"
        >
          <p className="text-xs leading-relaxed text-[var(--color-muted)]">
            Provider selection and runtime endpoint configuration will be
            available once backend multi-provider routing is implemented.
          </p>
        </ConfigurationPanel>

        <ConfigurationPanel
          icon={Cloud}
          title="Cloud-Hosted Open-Source Models"
          description="Route agent inference to hosted model providers."
          status="planned"
          statusLabel="Planned"
        >
          <p className="text-xs leading-relaxed text-[var(--color-muted)]">
            API credentials and provider secrets will be managed exclusively on
            the backend, never exposed in browser code.
          </p>
        </ConfigurationPanel>
      </div>
    </div>
  )
}
