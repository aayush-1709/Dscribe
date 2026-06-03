'use client'

import React from 'react'
import { CheckCircle, AlertCircle } from 'lucide-react'

interface BottomStatusBarProps {
  status: 'idle' | 'processing' | 'complete' | 'warning'
  message: string
}

export function BottomStatusBar({ status, message }: BottomStatusBarProps) {
  const statusConfig = {
    idle: { bg: 'bg-muted', icon: null, textColor: 'text-muted-foreground' },
    processing: { bg: 'bg-accent/10', icon: null, textColor: 'text-accent' },
    complete: { bg: 'bg-green-50', icon: CheckCircle, textColor: 'text-emerald-600' },
    warning: { bg: 'bg-orange-50', icon: AlertCircle, textColor: 'text-orange-600' },
  }

  const config = statusConfig[status]
  const IconComponent = config.icon

  return (
    <div className={`h-12 px-6 flex items-center gap-2 border-t border-border ${config.bg}`}>
      {IconComponent && <IconComponent className={`w-4 h-4 ${config.textColor}`} />}
      <span className={`text-sm ${config.textColor}`}>{message}</span>
    </div>
  )
}
