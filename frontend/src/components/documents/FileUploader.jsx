import { useImperativeHandle, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Loader2, Upload } from 'lucide-react'
import { uploadDocument } from '../../services/documentService'

const MAX_BYTES = 10 * 1024 * 1024

export default function FileUploader({ triggerRef, onUploadComplete }) {
  const inputRef = useRef(null)
  const [isDragging, setIsDragging] = useState(false)
  const [isUploading, setIsUploading] = useState(false)
  const [feedback, setFeedback] = useState(null)

  useImperativeHandle(triggerRef, () => ({
    openFilePicker: () => {
      if (!isUploading) inputRef.current?.click()
    },
  }))

  const handleFile = async (file) => {
    if (!file || isUploading) return
    setFeedback(null)

    if (!file.name.toLowerCase().endsWith('.pdf')) {
      setFeedback({
        type: 'error',
        message: 'Only PDF files are allowed.',
      })
      return
    }

    if (file.size === 0) {
      setFeedback({
        type: 'error',
        message: 'Selected file is empty.',
      })
      return
    }

    if (file.size > MAX_BYTES) {
      setFeedback({
        type: 'error',
        message: 'File size exceeds the 10 MB limit.',
      })
      return
    }

    setIsUploading(true)
    try {
      const result = await uploadDocument(file)
      const pages = result.ingestion?.total_pages
      const chunks = result.ingestion?.stored_chunks
      const summary =
        pages !== undefined && chunks !== undefined
          ? ` (${pages} pages, ${chunks} chunks)`
          : ''

      setFeedback({
        type: 'success',
        message: `${result.message || 'Document uploaded and indexed.'} — ${result.filename}${summary}`,
      })
      onUploadComplete?.(result)
    } catch (err) {
      if (err.status === 409) {
        setFeedback({
          type: 'duplicate',
          message:
            err.detail?.message ||
            err.message ||
            'This document has already been uploaded.',
          existingId: err.detail?.existing_document_id,
          existingStatus: err.detail?.status,
        })
      } else {
        setFeedback({
          type: 'error',
          message:
            err.message ||
            'Failed to upload document. Ensure the backend server is running.',
        })
      }
    } finally {
      setIsUploading(false)
    }
  }

  const handleDrop = (event) => {
    event.preventDefault()
    setIsDragging(false)
    const file = event.dataTransfer.files?.[0]
    handleFile(file)
  }

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        onClick={() => {
          if (!isUploading) inputRef.current?.click()
        }}
        onKeyDown={(e) => {
          if ((e.key === 'Enter' || e.key === ' ') && !isUploading) {
            e.preventDefault()
            inputRef.current?.click()
          }
        }}
        onDragOver={(e) => {
          e.preventDefault()
          if (!isUploading) setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-6 py-8 text-center transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936] ${
          isDragging
            ? 'border-[#E87936] bg-[#FCEBDD]/50'
            : 'border-[#E9E6DF] bg-white hover:border-[#E87936]/60 hover:bg-[#FCEBDD]/20'
        } ${isUploading ? 'pointer-events-none opacity-80' : ''}`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".pdf,application/pdf"
          disabled={isUploading}
          onChange={(e) => {
            const file = e.target.files?.[0]
            e.target.value = ''
            handleFile(file)
          }}
          className="hidden"
        />

        <div
          className={`mb-3 flex h-10 w-10 items-center justify-center rounded-md transition-colors ${
            isDragging
              ? 'bg-[#E87936] text-white'
              : 'bg-[#FCEBDD] text-[#E87936]'
          }`}
        >
          {isUploading ? (
            <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
          ) : (
            <Upload className="h-5 w-5" aria-hidden="true" />
          )}
        </div>

        <h2 className="text-sm font-semibold text-[#24231F]">
          {isUploading ? 'Uploading and indexing PDF...' : 'Upload your documents'}
        </h2>
        <p className="mt-1 text-xs text-[#858078]">
          {isUploading
            ? 'Extracting text, generating embeddings, and registering in ChromaDB.'
            : 'Drag and drop PDF files here, or browse your computer.'}
        </p>

        <div className="mt-3 flex flex-wrap items-center justify-center gap-x-4 gap-y-1 text-[11px] text-[#858078]">
          <span>Supported format: PDF</span>
          <span aria-hidden="true">·</span>
          <span>Maximum file size: 10 MB per file</span>
        </div>

        <button
          type="button"
          disabled={isUploading}
          onClick={(e) => {
            e.stopPropagation()
            inputRef.current?.click()
          }}
          className="mt-4 inline-flex items-center gap-1.5 rounded-md border border-[#E9E6DF] bg-[#F8F7F4] px-3.5 py-1.5 text-xs font-medium text-[#24231F] transition-colors hover:bg-[#F0EEE9] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#E87936]"
        >
          <span>{isUploading ? 'Indexing...' : 'Browse Files'}</span>
        </button>
      </div>

      {feedback && (
        <div
          role={feedback.type === 'error' ? 'alert' : 'status'}
          className={`flex items-start gap-2 rounded-md border px-3.5 py-2.5 text-xs ${
            feedback.type === 'success'
              ? 'border-emerald-200 bg-emerald-50 text-emerald-900'
              : feedback.type === 'duplicate'
                ? 'border-amber-200 bg-amber-50 text-amber-900'
                : 'border-red-200 bg-red-50 text-red-900'
          }`}
        >
          {feedback.type === 'success' ? (
            <CheckCircle2
              className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600"
              aria-hidden="true"
            />
          ) : (
            <AlertCircle
              className={`mt-0.5 h-4 w-4 shrink-0 ${
                feedback.type === 'duplicate'
                  ? 'text-amber-600'
                  : 'text-red-600'
              }`}
              aria-hidden="true"
            />
          )}
          <div className="min-w-0">
            <p className="font-medium">{feedback.message}</p>
            {feedback.existingId && (
              <p className="mt-0.5 font-mono text-[11px] opacity-85">
                Existing ID: {feedback.existingId}
                {feedback.existingStatus ? ` (${feedback.existingStatus})` : ''}
              </p>
            )}
          </div>
        </div>
      )}
    </div>
  )
}
