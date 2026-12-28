import { useState } from 'react'
import type { Draft } from './api'

export function ListingPreview({ draft }: { draft: Draft }) {
  const cut = [...new Set(draft.rejected.map((r) => r.term))]
  return (
    <article className="preview" aria-label="Your listing">
      <p className="preview-title">{draft.title}</p>
      <p className="preview-description">{draft.description}</p>
      <div className="preview-actions">
        <CopyButton text={draft.title} label="Copy title" />
        <CopyButton text={draft.description} label="Copy description" />
      </div>
      {cut.length > 0 && (
        <p className="preview-cut">
          Left out because you haven't confirmed {cut.length === 1 ? 'it' : 'them'}: {cut.join(', ')}.
          {draft.used_fallback && ' The writer kept adding them, so this is a plain description made from your details only.'}
        </p>
      )}
    </article>
  )
}

function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false)
  async function copy() {
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  return (
    <button type="button" className="secondary" onClick={copy}>
      {copied ? 'Copied' : label}
    </button>
  )
}
