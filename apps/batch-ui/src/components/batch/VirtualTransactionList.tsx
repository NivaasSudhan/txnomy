import { FixedSizeList as List } from 'react-window'
import { TransactionRow } from './TransactionRow'
import type { Transaction } from '@/lib/types'

interface VirtualTransactionListProps {
  transactions: Transaction[]
  selectedTransaction: Transaction | null
  onSelectTransaction: (transaction: Transaction) => void
}

const ROW_HEIGHT = 60

export function VirtualTransactionList({
  transactions,
  selectedTransaction,
  onSelectTransaction,
}: VirtualTransactionListProps) {
  const Row = ({ index, style }: { index: number; style: React.CSSProperties }) => {
    const transaction = transactions[index]
    const isSelected = selectedTransaction?.id === transaction.id

    return (
      <div style={style}>
        <div className="px-2">
          <TransactionRow
            transaction={transaction}
            isSelected={isSelected}
            onClick={() => onSelectTransaction(transaction)}
          />
        </div>
      </div>
    )
  }

  if (transactions.length === 0) {
    return (
      <div className="flex items-center justify-center h-full">
        <p className="text-muted-foreground">No transactions to display</p>
      </div>
    )
  }

  return (
    <List
      height={600}
      itemCount={transactions.length}
      itemSize={ROW_HEIGHT}
      width="100%"
      className="rounded-md border"
    >
      {Row}
    </List>
  )
}

