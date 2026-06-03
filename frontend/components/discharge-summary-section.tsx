'use client'

import React from 'react'
import { AlertCircle, AlertTriangle } from 'lucide-react'
import { Card } from './ui/card'

interface SectionField {
  label: string
  value: string | React.ReactNode
  missing?: boolean
  warning?: boolean
  warningMessage?: string
}

interface DischargeSummarySectionProps {
  title: string
  fields: SectionField[]
  hasFlag?: boolean
}

export function DischargeSummarySection({
  title,
  fields,
  hasFlag,
}: DischargeSummarySectionProps) {
  return (
    <Card className={`p-5 ${hasFlag ? 'border-destructive border-2' : 'border-border'}`}>
      <div className="mb-4 flex items-start justify-between">
        <h3 className="text-base font-semibold text-foreground">{title}</h3>
        {hasFlag && (
          <div className="flex items-center gap-1 bg-red-50 px-2 py-1 rounded">
            <AlertCircle className="w-4 h-4 text-destructive" />
            <span className="text-xs font-medium text-destructive">Missing</span>
          </div>
        )}
      </div>

      <div className="space-y-3">
        {fields.map((field, idx) => (
          <div key={idx} className="flex justify-between items-start gap-4">
            <span className="text-sm font-medium text-muted-foreground min-w-32">
              {field.label}
            </span>
            <div className="flex-1">
              {field.missing ? (
                <div className="p-3 bg-red-50 border border-destructive rounded text-destructive text-sm">
                  No data provided
                </div>
              ) : field.warning ? (
                <div className="space-y-1">
                  <div className="p-3 bg-orange-50 border border-orange-300 rounded text-sm text-orange-900 flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                    <span>{field.value}</span>
                  </div>
                  {field.warningMessage && (
                    <p className="text-xs text-muted-foreground">{field.warningMessage}</p>
                  )}
                </div>
              ) : (
                <span className="text-sm text-foreground">{field.value}</span>
              )}
            </div>
          </div>
        ))}
      </div>
    </Card>
  )
}
