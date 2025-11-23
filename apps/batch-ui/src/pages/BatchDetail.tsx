import { useState, useMemo, useRef } from 'react'
import { useParams, useNavigate } from 'react-router-dom'
import { ArrowLeft, Download, Filter } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Progress } from '@/components/ui/progress'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useBatchStatus, useBatchResults } from '@/hooks/useBatchData'
import { getBatchResults } from '@/lib/api'
import { useToast } from '@/components/ui/use-toast'
import { VirtualTransactionList } from '@/components/batch/VirtualTransactionList'
import { Inspector } from '@/components/explainability/Inspector'
import { useKeyboardShortcuts } from '@/hooks/useKeyboardShortcuts'
import type { Transaction } from '@/lib/types'

export default function BatchDetail() {
  const { batchId } = useParams<{ batchId: string }>()
  const navigate = useNavigate()
  const { toast } = useToast()
  const [selectedTransaction, setSelectedTransaction] = useState<Transaction | null>(null)
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null)
  const [filter, setFilter] = useState<'all' | 'low_confidence' | 'needs_feedback' | 'errors'>('all')
  const categorySelectorRef = useRef<HTMLButtonElement>(null)
  // Track transaction updates (optimistic updates)
  const [transactionUpdates, setTransactionUpdates] = useState<Map<string, Partial<Transaction>>>(new Map())

  const { data: batch, isLoading: statusLoading } = useBatchStatus(batchId || '')
  const { data: batchResults, isLoading: resultsLoading } = useBatchResults(
    batchId || '',
    batch?.status === 'completed' || batch?.status === 'failed'
  )

  const transactions = useMemo(() => {
    const allTransactions: Transaction[] = []
    
    // CRITICAL FIX: Use results array if available (new format), otherwise fallback to low_confidence
    if (batchResults?.results && Array.isArray(batchResults.results)) {
      // New format: all results in results array
      const resultTxs = (batchResults.results as any[]).map((item: any) => {
        const txId = item.id || item.transaction_id || `${batchId}_${item.index ?? 0}`
        const updates = transactionUpdates.get(txId) || {}
        return {
          id: txId,
          transaction_string: item.transaction_string || '',
          category: updates.category ?? item.category ?? 'Unknown',
          confidence: updates.confidence ?? item.confidence ?? 0.0,
          sub_category: item.sub_category,
          source: item.source,
          decision: item.decision,
          reasons: item.reasons || [],
          merchant_clean_name: item.merchant_clean_name,
          merchant_identifier: item.merchant_identifier,
          index: item.index ?? 0,
          needs_feedback: (item.confidence ?? 0.0) < 0.65 || !!item.error,
          error: item.error,
          ...item, // Include any other fields from the API
          ...updates, // Apply optimistic updates
        }
      })
      allTransactions.push(...resultTxs)
    } else {
      // Fallback: old format with low_confidence and errors
      // Add low confidence items with generated IDs
      if (batchResults?.low_confidence) {
        const lowConfidenceTxs = (batchResults.low_confidence as any[]).map((item: any, idx: number) => {
          const txId = `${batchId}_${item.index ?? idx}`
          const updates = transactionUpdates.get(txId) || {}
          return {
            id: txId, // Generate transaction ID
            transaction_string: item.transaction_string || '',
            category: updates.category ?? item.category ?? 'Unknown',
            confidence: updates.confidence ?? item.confidence ?? 0.0,
            index: item.index ?? idx,
            needs_feedback: updates.hasFeedback !== false, // Default true, can be set to false after feedback
            ...item, // Include any other fields from the API
            ...updates, // Apply optimistic updates
          }
        })
        allTransactions.push(...lowConfidenceTxs)
      }
      
      // Add error items (convert errors to Transaction format) with generated IDs
      if (batchResults?.errors) {
        const errorTransactions: Transaction[] = batchResults.errors.map((err: any, idx: number) => ({
          id: `${batchId}_${err.index ?? idx}`, // Generate transaction ID
          transaction_string: err.text || err.transaction_string || 'Unknown transaction',
          category: 'ERROR',
          confidence: 0.0,
          index: err.index ?? idx,
          error: err.error,
          needs_feedback: true,
        }))
        allTransactions.push(...errorTransactions)
      }
      
      // Also check batch.errors from status endpoint
      if (batch?.errors?.sample_errors) {
        const statusErrorTransactions: Transaction[] = batch.errors.sample_errors.map((err: any, idx: number) => ({
          id: `${batchId}_${err.index ?? idx}`, // Generate transaction ID
          transaction_string: err.text || err.transaction_string || 'Unknown transaction',
          category: 'ERROR',
          confidence: 0.0,
          index: err.index ?? idx,
          error: err.error,
          needs_feedback: true,
        }))
        // Only add if not already in allTransactions (avoid duplicates)
        const existingIds = new Set(allTransactions.map(t => t.id))
        statusErrorTransactions.forEach(txn => {
          if (!existingIds.has(txn.id)) {
            allTransactions.push(txn)
          }
        })
      }
    }
    
    return allTransactions
  }, [batchResults, batch, batchId, transactionUpdates])

  const filteredTransactions = useMemo(() => {
    if (filter === 'all') return transactions
    if (filter === 'low_confidence') {
      return transactions.filter(txn => txn.confidence !== undefined && txn.confidence < 0.65 && !txn.error)
    }
    if (filter === 'needs_feedback') {
      return transactions.filter(txn => txn.needs_feedback || txn.error)
    }
    // Add error filter
    if (filter === 'errors') {
      return transactions.filter(txn => txn.error)
    }
    return transactions
  }, [transactions, filter])

  // Keyboard shortcuts
  useKeyboardShortcuts({
    onNext: () => {
      if (selectedIndex === null || selectedIndex >= filteredTransactions.length - 1) {
        if (filteredTransactions.length > 0) {
          setSelectedIndex(0)
          setSelectedTransaction(filteredTransactions[0])
        }
      } else {
        const newIndex = selectedIndex + 1
        setSelectedIndex(newIndex)
        setSelectedTransaction(filteredTransactions[newIndex])
      }
    },
    onPrev: () => {
      if (selectedIndex === null || selectedIndex <= 0) {
        if (filteredTransactions.length > 0) {
          const lastIndex = filteredTransactions.length - 1
          setSelectedIndex(lastIndex)
          setSelectedTransaction(filteredTransactions[lastIndex])
        }
      } else {
        const newIndex = selectedIndex - 1
        setSelectedIndex(newIndex)
        setSelectedTransaction(filteredTransactions[newIndex])
      }
    },
    onDeselect: () => {
      setSelectedIndex(null)
      setSelectedTransaction(null)
    },
    onFocusCategory: () => {
      categorySelectorRef.current?.focus()
    },
    enabled: true,
  })

  // Handle feedback submission - update transaction optimistically
  const handleFeedbackSubmitted = (updatedCategory?: string) => {
    if (!selectedTransaction) return
    
    const txId = selectedTransaction.id
    if (!txId) return
    
    // Update the transaction in our local state
    const updates: Partial<Transaction> = {
      hasFeedback: false, // Mark as feedback submitted
    }
    
    if (updatedCategory) {
      updates.category = updatedCategory
      updates.confidence = 0.95 // High confidence after correction
      updates.source = 'HITL'  // Human-in-the-Loop correction
    }
    
    // Update the map
    setTransactionUpdates(prev => {
      const newMap = new Map(prev)
      newMap.set(txId, { ...newMap.get(txId), ...updates })
      return newMap
    })
    
    // Update selected transaction immediately
    if (updatedCategory) {
      setSelectedTransaction(prev => prev ? {
        ...prev,
        category: updatedCategory,
        confidence: 0.95,
        source: 'HITL',  // Human-in-the-Loop correction
        hasFeedback: false,
      } : null)
    } else {
      setSelectedTransaction(prev => prev ? {
        ...prev,
        hasFeedback: false,
      } : null)
    }
  }

  const handleSelectTransaction = (transaction: Transaction) => {
    const index = filteredTransactions.findIndex(t => t.id === transaction.id)
    setSelectedIndex(index >= 0 ? index : null)
    setSelectedTransaction(transaction)
  }

  const handleExport = async (format: 'csv' | 'json') => {
    if (!batchId) return
    try {
      await getBatchResults(batchId, format)
      toast({
        title: 'Export successful',
        description: format === 'csv' 
          ? 'CSV file downloaded successfully' 
          : 'JSON file downloaded successfully',
      })
    } catch (error: any) {
      console.error('Export error:', error)
      toast({
        title: 'Export failed',
        description: error.message || 'Failed to export batch results. Please try again.',
        variant: 'destructive',
      })
    }
  }

  if (statusLoading) {
    return (
      <div className="container mx-auto p-6 max-w-7xl">
        <div className="flex items-center justify-center py-12">
          <p className="text-muted-foreground">Loading batch status...</p>
        </div>
      </div>
    )
  }

  if (!batch) {
    return (
      <div className="container mx-auto p-6 max-w-7xl">
        <Card>
          <CardContent className="py-12 text-center">
            <p className="text-muted-foreground">Batch not found</p>
            <Button onClick={() => navigate('/batches')} className="mt-4">
              Back to Batches
            </Button>
          </CardContent>
        </Card>
      </div>
    )
  }

  const progress =
    batch.total_transactions > 0
      ? (batch.processed_transactions / batch.total_transactions) * 100
      : 0

  const getStatusBadge = () => {
    switch (batch.status) {
      case 'queued':
        return <Badge variant="secondary">Queued</Badge>
      case 'processing':
        return <Badge variant="default">Processing</Badge>
      case 'completed':
        return <Badge variant="default" className="bg-green-600">Completed</Badge>
      case 'failed':
        return <Badge variant="destructive">Failed</Badge>
      default:
        return <Badge variant="secondary">{batch.status}</Badge>
    }
  }

  return (
    <div className="container mx-auto p-6 max-w-7xl h-[calc(100vh-3rem)] flex flex-col">
      {/* Logo */}
      <div className="mb-6 flex items-center justify-center">
        <h1 
          className="text-5xl font-bold tracking-tight select-none flex items-center"
          style={{
            fontFamily: '"Space Mono", "SF Mono", "Monaco", "Inconsolata", "Fira Code", "Droid Sans Mono", "Source Code Pro", monospace',
            color: '#064e3b',
            letterSpacing: '-0.01em',
            fontWeight: 700,
            textShadow: '0 0 5px rgba(5, 150, 105, 0.15)',
          }}
        >
          TXNomy
          <span 
            className="inline-block ml-0.5 text-emerald-600"
            style={{
              animation: 'blink 1s step-end infinite',
              fontSize: 'inherit',
            }}
          >
            _
          </span>
        </h1>
        <style>{`
          @keyframes blink {
            0%, 50% { opacity: 1; }
            51%, 100% { opacity: 0; }
          }
        `}</style>
      </div>
      
      {/* Header */}
      <div className="mb-6">
        <div className="flex items-center gap-4 mb-4">
          <Button variant="ghost" size="icon" onClick={() => navigate('/batches')}>
            <ArrowLeft className="h-4 w-4" />
          </Button>
          <div className="flex-1">
            <h2 className="text-xl font-semibold">Batch Details</h2>
            <p className="text-muted-foreground text-sm mt-1">
              {batchId?.substring(0, 8)}...
            </p>
          </div>
          {getStatusBadge()}
          <div className="flex gap-2">
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleExport('csv')}
              title="Export all batch results (low confidence + errors) to CSV"
            >
              <Download className="h-4 w-4 mr-2" />
              CSV
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => handleExport('json')}
              title="Export all batch results (low confidence + errors) to JSON"
            >
              <Download className="h-4 w-4 mr-2" />
              JSON
            </Button>
          </div>
        </div>

        {/* Progress Section */}
        <Card>
          <CardHeader>
            <div className="flex items-center justify-between">
              <CardTitle className="text-lg">Progress</CardTitle>
              <CardDescription>
                {batch.processed_transactions} / {batch.total_transactions} processed
              </CardDescription>
            </div>
          </CardHeader>
          <CardContent className="space-y-4">
            <Progress value={progress} className="h-2" />
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              <div>
                <p className="text-sm text-muted-foreground">Total</p>
                <p className="text-2xl font-bold">{batch.total_transactions}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Processed</p>
                <p className="text-2xl font-bold">{batch.processed_transactions}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Errors</p>
                <p className="text-2xl font-bold text-destructive">{batch.error_count || 0}</p>
              </div>
              <div>
                <p className="text-sm text-muted-foreground">Low Confidence</p>
                <p className="text-2xl font-bold text-yellow-600">
                  {batchResults?.low_confidence_count || batch.summary?.low_confidence_count || 0}
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* Main Content - Split View */}
      <div className="flex-1 grid grid-cols-1 lg:grid-cols-[30%_70%] gap-6 min-h-0">
        {/* Left Panel - Transaction List */}
        <Card className="flex flex-col min-h-0">
          <CardHeader>
            <div className="flex items-center justify-between">
              <CardTitle className="text-lg">Transactions</CardTitle>
              <div className="flex items-center gap-2">
                <Filter className="h-4 w-4 text-muted-foreground" />
                <Select value={filter} onValueChange={(v: any) => setFilter(v)}>
                  <SelectTrigger className="w-32">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="all">All</SelectItem>
                    <SelectItem value="errors">Errors</SelectItem>
                    <SelectItem value="low_confidence">Low Confidence</SelectItem>
                    <SelectItem value="needs_feedback">Needs Feedback</SelectItem>
                  </SelectContent>
                </Select>
              </div>
            </div>
            <CardDescription>
              {filteredTransactions.length} transaction(s) shown
              {batch && batch.total_transactions > filteredTransactions.length && (
                <span className="text-xs text-muted-foreground ml-2">
                  ({batch.total_transactions - filteredTransactions.length} high confidence hidden)
                </span>
              )}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 min-h-0">
            {resultsLoading ? (
              <div className="flex items-center justify-center py-12">
                <p className="text-muted-foreground">Loading transactions...</p>
              </div>
            ) : filteredTransactions.length === 0 ? (
              <div className="flex items-center justify-center py-12">
                <p className="text-muted-foreground">No transactions found</p>
              </div>
            ) : (
              <VirtualTransactionList
                transactions={filteredTransactions}
                selectedTransaction={selectedTransaction}
                onSelectTransaction={handleSelectTransaction}
              />
            )}
          </CardContent>
        </Card>

        {/* Right Panel - Inspector */}
        <Card className="flex flex-col min-h-0">
          <CardHeader>
            <CardTitle className="text-lg">Transaction Details</CardTitle>
            <CardDescription>
              {selectedTransaction
                ? 'Classification details and feedback'
                : 'Select a transaction to view details'}
            </CardDescription>
          </CardHeader>
          <CardContent className="flex-1 min-h-0 overflow-auto">
            {selectedTransaction ? (
              <Inspector 
                transaction={selectedTransaction} 
                batchId={batchId}
                onFeedbackSubmitted={handleFeedbackSubmitted}
              />
            ) : (
              <div className="flex items-center justify-center h-full">
                <p className="text-muted-foreground">Select a transaction to view details</p>
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

