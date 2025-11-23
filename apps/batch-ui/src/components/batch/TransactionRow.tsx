import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'
import type { Transaction } from '@/lib/types'

interface TransactionRowProps {
  transaction: Transaction
  isSelected: boolean
  onClick: () => void
}

export function TransactionRow({ transaction, isSelected, onClick }: TransactionRowProps) {
  const getConfidenceColor = (confidence: number) => {
    if (confidence >= 0.85) return 'bg-green-500'
    if (confidence >= 0.60) return 'bg-yellow-500'
    return 'bg-red-500'
  }

  return (
    <div
      className={cn(
        'border rounded-md p-3 cursor-pointer transition-all hover:shadow-md',
        isSelected
          ? 'border-primary border-l-4 bg-primary/5'
          : 'border-border hover:border-primary/50'
      )}
      onClick={onClick}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0">
          <p className="text-sm font-medium truncate mb-1">
            {transaction.transaction_string}
          </p>
          <div className="flex items-center gap-2 flex-wrap">
            <Badge variant="outline" className="text-xs">
              {transaction.category}
            </Badge>
            {transaction.source && (
              <Badge 
                variant="secondary" 
                className={cn(
                  "text-xs",
                  // Highlight HITL and community-learned sources
                  (transaction.source === 'HITL' ||
                   transaction.source.includes('CROWD') || 
                   transaction.source.includes('KNOWN') || 
                   transaction.source.includes('database') ||
                   transaction.source.includes('cache')) 
                    ? transaction.source === 'HITL'
                      ? "bg-blue-100 text-blue-800 border-blue-300"  // HITL gets blue
                      : "bg-green-100 text-green-800 border-green-300"  // Community gets green
                    : ""
                )}
                title={
                  transaction.source === 'HITL' 
                    ? "This transaction was corrected by a human user (Human-in-the-Loop)" 
                    : transaction.source.includes('CROWD') || transaction.source.includes('KNOWN') 
                    ? "This transaction was classified using community-learned knowledge!" 
                    : undefined}
              >
                {transaction.source === 'HITL' ? '👤 HITL' :
                 transaction.source.includes('CROWD') ? '🌐 Community' :
                 transaction.source.includes('KNOWN') ? '✅ Known Merchant' :
                 transaction.source.includes('database') ? '💾 Database' :
                 transaction.source.includes('cache') ? '⚡ Cache' :
                 transaction.source}
              </Badge>
            )}
          </div>
        </div>
        <div className="flex flex-col items-end gap-2">
          <Badge
            variant="outline"
            className={cn(
              'text-xs',
              transaction.confidence >= 0.85
                ? 'border-green-500 text-green-700'
                : transaction.confidence >= 0.60
                ? 'border-yellow-500 text-yellow-700'
                : 'border-red-500 text-red-700'
            )}
          >
            {(transaction.confidence * 100).toFixed(0)}%
          </Badge>
          <div className="w-16 h-1.5 bg-secondary rounded-full overflow-hidden">
            <div
              className={cn('h-full', getConfidenceColor(transaction.confidence))}
              style={{ width: `${transaction.confidence * 100}%` }}
            />
          </div>
        </div>
      </div>
    </div>
  )
}

