import { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { ChevronDown, ChevronUp } from 'lucide-react'
import type { Transaction } from '@/lib/types'

interface EvidencePanelProps {
  transaction: Transaction
}

export function EvidencePanel({ transaction }: EvidencePanelProps) {
  const [isOpen, setIsOpen] = useState(false)

  // Evidence is collapsible by default to reduce cognitive load
  // For MVP, we show minimal evidence if available
  const hasEvidence = transaction.source && transaction.merchant_clean_name

  if (!hasEvidence) {
    return null
  }

  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-lg">Evidence</CardTitle>
            <CardDescription>
              Supporting information for this classification
            </CardDescription>
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setIsOpen(!isOpen)}
          >
            {isOpen ? (
              <ChevronUp className="h-4 w-4" />
            ) : (
              <ChevronDown className="h-4 w-4" />
            )}
          </Button>
        </div>
      </CardHeader>
      {isOpen && (
        <CardContent className="space-y-2 text-sm">
          {transaction.merchant_clean_name && (
            <div>
              <span className="font-medium">Matched Merchant:</span>{' '}
              <span className="text-muted-foreground">
                {transaction.merchant_clean_name}
              </span>
            </div>
          )}
          {transaction.merchant_identifier && (
            <div>
              <span className="font-medium">Merchant ID:</span>{' '}
              <span className="text-muted-foreground font-mono text-xs">
                {transaction.merchant_identifier}
              </span>
            </div>
          )}
          {transaction.source && (
            <div>
              <span className="font-medium">Source:</span>{' '}
              <span className="text-muted-foreground">{transaction.source}</span>
            </div>
          )}
        </CardContent>
      )}
    </Card>
  )
}

