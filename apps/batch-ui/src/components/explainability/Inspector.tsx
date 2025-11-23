import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Separator } from '@/components/ui/separator'
import { ConfidenceBadge } from './ConfidenceBadge'
import { ReasonsList } from './ReasonsList'
import { EvidencePanel } from './EvidencePanel'
import { FeedbackPanel } from '@/components/hitl/FeedbackPanel'
import type { Transaction } from '@/lib/types'

interface InspectorProps {
  transaction: Transaction
  batchId?: string
  onFeedbackSubmitted?: (updatedCategory?: string) => void
}

export function Inspector({ transaction, batchId, onFeedbackSubmitted }: InspectorProps) {
  return (
    <div className="space-y-4">
      {/* Transaction Info */}
      <Card>
        <CardHeader>
          <CardTitle className="text-lg">Transaction</CardTitle>
        </CardHeader>
        <CardContent>
          <p className="text-sm font-mono break-all">{transaction.transaction_string}</p>
          {transaction.merchant_clean_name && (
            <p className="text-xs text-muted-foreground mt-1">
              Merchant: {transaction.merchant_clean_name}
            </p>
          )}
        </CardContent>
      </Card>

      {/* Classification Result */}
      <Card>
        <CardHeader>
          <CardTitle className="text-lg">Classification</CardTitle>
          <CardDescription>
            Predicted category with confidence score
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium">Category</p>
              <p className="text-xl font-bold mt-1">{transaction.category}</p>
              {transaction.sub_category && (
                <p className="text-sm text-muted-foreground mt-1">
                  {transaction.sub_category}
                </p>
              )}
            </div>
            <ConfidenceBadge confidence={transaction.confidence} source={transaction.source} />
          </div>
        </CardContent>
      </Card>

      {/* Reasons */}
      {transaction.reasons && transaction.reasons.length > 0 && (
        <ReasonsList reasons={transaction.reasons} source={transaction.source} />
      )}

      {/* Evidence */}
      <EvidencePanel transaction={transaction} />

      <Separator />

      {/* Feedback Panel */}
      <FeedbackPanel 
        transaction={transaction} 
        batchId={batchId} 
        onFeedbackSubmitted={onFeedbackSubmitted}
      />
    </div>
  )
}

