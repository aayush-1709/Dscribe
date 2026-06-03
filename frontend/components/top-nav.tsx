'use client'

import React from 'react'
import { Flag, HelpCircle } from 'lucide-react'
import { Button } from './ui/button'

interface TopNavProps {
  flagCount?: number
  sessionId?: string | null
}

export function TopNav({ flagCount = 0, sessionId }: TopNavProps) {
  return (
    <nav className="flex items-center justify-between h-16 px-6 bg-white border-b border-border sticky top-0 z-40">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <div className="w-8 h-8 rounded bg-primary flex items-center justify-center">
            <span className="text-sm font-bold text-white">D</span>
          </div>
          <h1 className="text-xl font-semibold text-foreground">Dscribe</h1>
        </div>
        {sessionId && (
          <span className="hidden md:inline text-xs text-muted-foreground font-mono bg-muted px-2 py-0.5 rounded">
            {sessionId.slice(0, 8)}…
          </span>
        )}
      </div>

      <div className="flex items-center gap-2">
        {flagCount > 0 && (
          <Button variant="outline" size="sm" className="gap-2" title={`${flagCount} clinical flag(s)`}>
            <Flag className="w-4 h-4 text-destructive" />
            <span className="text-destructive font-medium">{flagCount}</span>
          </Button>
        )}
        <Button variant="ghost" size="icon" title="Help">
          <HelpCircle className="w-4 h-4" />
        </Button>
      </div>
    </nav>
  )
}
