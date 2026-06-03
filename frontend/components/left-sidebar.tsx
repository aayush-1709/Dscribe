'use client'

import React, { useState, useRef, useCallback } from 'react'
import { FileUp, X, FileText, AlertCircle, CheckCircle, Loader } from 'lucide-react'
import { Button } from './ui/button'
import type { IngestionResult } from '@/types'

interface LeftSidebarProps {
  onUpload: (files: File[]) => void
  isUploading: boolean
  sessionId: string | null
  ingestResult: IngestionResult | null
}

const ACCEPTED_TYPES = ['application/pdf']
const MAX_SIZE_MB = 50

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function LeftSidebar({ onUpload, isUploading, sessionId, ingestResult }: LeftSidebarProps) {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [dragActive, setDragActive] = useState(false)
  const [fileErrors, setFileErrors] = useState<string[]>([])
  const inputRef = useRef<HTMLInputElement>(null)

  // ── File validation ──────────────────────────────────────────────────────

  const validateFiles = useCallback((files: File[]): { valid: File[]; errors: string[] } => {
    const valid: File[] = []
    const errors: string[] = []
    for (const f of files) {
      if (!ACCEPTED_TYPES.includes(f.type) && !f.name.endsWith('.pdf')) {
        errors.push(`${f.name}: only PDF files are accepted`)
        continue
      }
      if (f.size > MAX_SIZE_MB * 1024 * 1024) {
        errors.push(`${f.name}: exceeds ${MAX_SIZE_MB} MB limit`)
        continue
      }
      valid.push(f)
    }
    return { valid, errors }
  }, [])

  const addFiles = useCallback((incoming: FileList | null) => {
    if (!incoming) return
    const { valid, errors } = validateFiles(Array.from(incoming))
    setFileErrors(errors)
    setSelectedFiles((prev) => {
      const names = new Set(prev.map((f) => f.name))
      return [...prev, ...valid.filter((f) => !names.has(f.name))]
    })
  }, [validateFiles])

  // ── Drag & drop handlers ─────────────────────────────────────────────────

  const onDragOver = (e: React.DragEvent) => { e.preventDefault(); setDragActive(true) }
  const onDragLeave = () => setDragActive(false)
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault()
    setDragActive(false)
    addFiles(e.dataTransfer.files)
  }

  // ── Upload handler ───────────────────────────────────────────────────────

  const handleUpload = () => {
    if (!selectedFiles.length || isUploading) return
    onUpload(selectedFiles)
  }

  const removeFile = (name: string) => {
    setSelectedFiles((prev) => prev.filter((f) => f.name !== name))
  }

  const clearAll = () => {
    setSelectedFiles([])
    setFileErrors([])
    if (inputRef.current) inputRef.current.value = ''
  }

  // ── Render ───────────────────────────────────────────────────────────────

  return (
    <div className="w-80 bg-white border-r border-border flex flex-col h-full">
      {/* Header */}
      <div className="p-4 border-b border-border">
        <h2 className="text-sm font-semibold text-foreground mb-3">Upload Documents</h2>

        {/* Drop zone */}
        <div
          onDragOver={onDragOver}
          onDragLeave={onDragLeave}
          onDrop={onDrop}
          onClick={() => !isUploading && inputRef.current?.click()}
          className={`relative border-2 border-dashed rounded-lg p-4 text-center cursor-pointer transition-all
            ${dragActive ? 'border-primary bg-primary/5' : 'border-border hover:border-primary/50 hover:bg-muted/30'}
            ${isUploading ? 'pointer-events-none opacity-60' : ''}`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            className="hidden"
            onChange={(e) => addFiles(e.target.files)}
            disabled={isUploading}
          />
          <FileUp className="w-6 h-6 text-muted-foreground mx-auto mb-2" />
          <p className="text-xs font-medium text-foreground">Drop PDFs here</p>
          <p className="text-xs text-muted-foreground mt-0.5">or click to browse</p>
          <p className="text-xs text-muted-foreground mt-1">PDF · max {MAX_SIZE_MB} MB each</p>
        </div>

        {/* Validation errors */}
        {fileErrors.length > 0 && (
          <div className="mt-2 space-y-1">
            {fileErrors.map((err, i) => (
              <p key={i} className="text-xs text-destructive flex items-center gap-1">
                <AlertCircle className="w-3 h-3 flex-shrink-0" />
                {err}
              </p>
            ))}
          </div>
        )}
      </div>

      {/* Selected files list */}
      <div className="flex-1 overflow-y-auto p-3">
        {selectedFiles.length === 0 && !ingestResult && (
          <p className="text-xs text-muted-foreground text-center mt-6 px-4">
            No files selected yet. Add PDFs above to get started.
          </p>
        )}

        {selectedFiles.length > 0 && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold text-muted-foreground uppercase">
                Selected ({selectedFiles.length})
              </span>
              {!isUploading && (
                <button onClick={clearAll} className="text-xs text-muted-foreground hover:text-destructive">
                  Clear all
                </button>
              )}
            </div>

            {selectedFiles.map((file) => (
              <div key={file.name} className="flex items-center gap-2 p-2 rounded-lg border border-border bg-muted/20">
                <FileText className="w-4 h-4 text-primary flex-shrink-0" />
                <div className="flex-1 min-w-0">
                  <p className="text-xs font-medium text-foreground truncate">{file.name}</p>
                  <p className="text-xs text-muted-foreground">{formatBytes(file.size)}</p>
                </div>
                {!isUploading && (
                  <button onClick={() => removeFile(file.name)} className="text-muted-foreground hover:text-destructive flex-shrink-0">
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>
            ))}

            {/* Upload button */}
            <Button
              onClick={handleUpload}
              disabled={isUploading || selectedFiles.length === 0}
              className="w-full mt-3 gap-2 bg-primary hover:bg-primary/90 text-white"
            >
              {isUploading ? (
                <>
                  <Loader className="w-4 h-4 animate-spin" />
                  Processing…
                </>
              ) : (
                <>
                  <FileUp className="w-4 h-4" />
                  Generate Summary
                </>
              )}
            </Button>
          </div>
        )}

        {/* Ingestion result summary */}
        {ingestResult && (
          <div className="mt-4 space-y-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground uppercase">
              <CheckCircle className="w-3.5 h-3.5 text-emerald-500" />
              Ingested Documents
            </div>

            {/* Document type breakdown */}
            <div className="space-y-1">
              {Object.entries(ingestResult.doc_type_summary ?? {}).map(([type, count]) => (
                <div key={type} className="flex justify-between items-center text-xs">
                  <span className="text-foreground capitalize">{type.replace(/_/g, ' ').toLowerCase()}</span>
                  <span className="bg-muted text-muted-foreground px-1.5 py-0.5 rounded text-xs">{count}</span>
                </div>
              ))}
            </div>

            <div className="flex justify-between text-xs text-muted-foreground pt-1 border-t border-border">
              <span>Total chunks</span>
              <span className="font-medium text-foreground">{ingestResult.total_chunks ?? 0}</span>
            </div>

            {(ingestResult.failed_docs?.length ?? 0) > 0 && (
              <div className="mt-2 space-y-1">
                <p className="text-xs font-semibold text-destructive">Failed to process:</p>
                {(ingestResult.failed_docs ?? []).map((f, i) => (
                  <p key={i} className="text-xs text-destructive flex items-center gap-1">
                    <AlertCircle className="w-3 h-3 flex-shrink-0" />
                    {f.filename}
                  </p>
                ))}
              </div>
            )}

            {/* Session ID */}
            <div className="pt-1 border-t border-border">
              <p className="text-xs text-muted-foreground">Session</p>
              <p className="text-xs font-mono text-foreground truncate">{ingestResult.session_id}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
