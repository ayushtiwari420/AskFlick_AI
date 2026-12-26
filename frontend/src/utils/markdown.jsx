import { useState } from 'react'
import { Check, Copy } from 'lucide-react'

function CodeBlock({ language, code }) {
  const [copied, setCopied] = useState(false)

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div className="my-3 overflow-hidden rounded-xl border border-[var(--color-border)] bg-[#060913]">
      <div className="flex items-center justify-between border-b border-[var(--color-border)]/80 bg-[var(--color-sidebar)] px-3.5 py-2 text-[11px] text-[var(--color-muted)]">
        <span className="font-mono">{language || 'code'}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[var(--color-muted)] transition-colors hover:bg-[var(--color-elevated)] hover:text-[var(--color-ink)]"
        >
          {copied ? (
            <>
              <Check
                className="h-3 w-3 text-[var(--color-success)]"
                aria-hidden="true"
              />
              <span className="text-[var(--color-success-ink)]">Copied</span>
            </>
          ) : (
            <>
              <Copy className="h-3 w-3" aria-hidden="true" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="overflow-x-auto p-3.5 text-xs leading-relaxed text-[var(--color-ink)]">
        <code className="font-mono">{code}</code>
      </pre>
    </div>
  )
}

function renderInline(text) {
  const tokens = text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g)
  return tokens.map((token, idx) => {
    if (token.startsWith('`') && token.endsWith('`') && token.length >= 2) {
      return (
        <code
          key={idx}
          className="rounded-md border border-[var(--color-border)]/60 bg-[var(--color-elevated)] px-1.5 py-0.5 font-mono text-[12px] text-[var(--color-accent-secondary)]"
        >
          {token.slice(1, -1)}
        </code>
      )
    }
    if (token.startsWith('**') && token.endsWith('**') && token.length >= 4) {
      return (
        <strong key={idx} className="font-semibold text-[var(--color-ink)]">
          {token.slice(2, -2)}
        </strong>
      )
    }
    if (token.startsWith('*') && token.endsWith('*') && token.length >= 2) {
      return (
        <em key={idx} className="italic">
          {token.slice(1, -1)}
        </em>
      )
    }
    return token
  })
}

export function MarkdownContent({ content }) {
  if (!content) return null

  const segments = content.split(/(```[\s\S]*?```)/g)

  return (
    <div className="space-y-2.5 text-sm leading-relaxed text-[var(--color-ink)]">
      {segments.map((segment, segIdx) => {
        if (segment.startsWith('```') && segment.endsWith('```')) {
          const inner = segment.slice(3, -3)
          const firstNewline = inner.indexOf('\n')
          const language =
            firstNewline === -1 ? '' : inner.slice(0, firstNewline).trim()
          const code =
            firstNewline === -1 ? inner : inner.slice(firstNewline + 1)
          return <CodeBlock key={segIdx} language={language} code={code} />
        }

        const lines = segment.split('\n')
        const blocks = []
        let listItems = []

        const flushList = (keyPrefix) => {
          if (listItems.length > 0) {
            blocks.push(
              <ul
                key={`${keyPrefix}-list`}
                className="list-disc space-y-1.5 pl-5 text-sm text-[var(--color-ink)]"
              >
                {listItems.map((item, i) => (
                  <li key={i}>{renderInline(item)}</li>
                ))}
              </ul>,
            )
            listItems = []
          }
        }

        lines.forEach((line, lineIdx) => {
          const trimmed = line.trim()
          if (!trimmed) {
            flushList(`${segIdx}-${lineIdx}`)
            return
          }

          if (trimmed.startsWith('### ')) {
            flushList(`${segIdx}-${lineIdx}`)
            blocks.push(
              <h3
                key={`${segIdx}-${lineIdx}`}
                className="pt-1.5 text-sm font-semibold text-[var(--color-ink)]"
              >
                {renderInline(trimmed.slice(4))}
              </h3>,
            )
          } else if (trimmed.startsWith('## ')) {
            flushList(`${segIdx}-${lineIdx}`)
            blocks.push(
              <h2
                key={`${segIdx}-${lineIdx}`}
                className="pt-1.5 text-base font-semibold text-[var(--color-ink)]"
              >
                {renderInline(trimmed.slice(3))}
              </h2>,
            )
          } else if (trimmed.startsWith('# ')) {
            flushList(`${segIdx}-${lineIdx}`)
            blocks.push(
              <h1
                key={`${segIdx}-${lineIdx}`}
                className="pt-1.5 text-lg font-semibold text-[var(--color-ink)]"
              >
                {renderInline(trimmed.slice(2))}
              </h1>,
            )
          } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
            listItems.push(trimmed.slice(2))
          } else if (trimmed.startsWith('> ')) {
            flushList(`${segIdx}-${lineIdx}`)
            blocks.push(
              <blockquote
                key={`${segIdx}-${lineIdx}`}
                className="border-l-2 border-[var(--color-accent)] pl-3.5 text-sm text-[var(--color-muted)]"
              >
                {renderInline(trimmed.slice(2))}
              </blockquote>,
            )
          } else {
            flushList(`${segIdx}-${lineIdx}`)
            blocks.push(
              <p key={`${segIdx}-${lineIdx}`}>{renderInline(trimmed)}</p>,
            )
          }
        })

        flushList(`${segIdx}-end`)
        return (
          <div key={segIdx} className="space-y-2">
            {blocks}
          </div>
        )
      })}
    </div>
  )
}
