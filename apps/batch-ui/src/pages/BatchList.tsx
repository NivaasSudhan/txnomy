import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import Papa from 'papaparse'
import { Plus, FileText, Clock, CheckCircle2, XCircle, Loader2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { FileUploader } from '@/components/ingestion/FileUploader'
import { ValidationPreview } from '@/components/ingestion/ValidationPreview'
import { useBatchList, useSubmitBatch } from '@/hooks/useBatchData'
import { useToast } from '@/components/ui/use-toast'
import type { BatchStatus } from '@/lib/types'

export default function BatchList() {
  const navigate = useNavigate()
  const { toast } = useToast()
  const [uploadDialogOpen, setUploadDialogOpen] = useState(false)
  const [validationDialogOpen, setValidationDialogOpen] = useState(false)
  const [parsedData, setParsedData] = useState<Papa.ParseResult<any> | null>(null)

  const { data: batches, isLoading } = useBatchList()
  const submitBatch = useSubmitBatch()

  const handleFileParsed = (data: Papa.ParseResult<any>) => {
    setParsedData(data)
    setValidationDialogOpen(true)
  }

  const handleStartProcessing = async (data: any[]) => {
    try {
      // Transform data to match API format
      const transactions = data.map((row) => ({
        transaction_string: row.transaction_string || row.description || row['Transaction'] || Object.values(row)[0],
        amount: row.amount ? parseFloat(row.amount) : undefined,
      })).filter(txn => txn.transaction_string)

      const result = await submitBatch.mutateAsync({ transactions })
      toast({
        title: 'Batch submitted',
        description: `Batch ${result.batch_id.substring(0, 8)}... has been queued for processing`,
      })
      setUploadDialogOpen(false)
      setValidationDialogOpen(false)
      setParsedData(null)
      // Navigate to batch detail
      navigate(`/batches/${result.batch_id}`)
    } catch (error: any) {
      toast({
        title: 'Failed to submit batch',
        description: error.message || 'An error occurred while submitting the batch',
        variant: 'destructive',
      })
    }
  }

  const getStatusBadge = (status: BatchStatus) => {
    switch (status) {
      case 'queued':
        return (
          <Badge variant="secondary" className="gap-1">
            <Clock className="h-3 w-3" />
            Queued
          </Badge>
        )
      case 'processing':
        return (
          <Badge variant="default" className="gap-1">
            <Loader2 className="h-3 w-3 animate-spin" />
            Processing
          </Badge>
        )
      case 'completed':
        return (
          <Badge variant="default" className="bg-green-600 gap-1">
            <CheckCircle2 className="h-3 w-3" />
            Completed
          </Badge>
        )
      case 'failed':
        return (
          <Badge variant="destructive" className="gap-1">
            <XCircle className="h-3 w-3" />
            Failed
          </Badge>
        )
      default:
        return <Badge variant="secondary">{status}</Badge>
    }
  }

  const batchesList = batches?.results || []

  return (
    <div className="container mx-auto p-6 max-w-7xl">
      {/* Logo */}
      <div className="mb-10 flex items-center justify-center">
        <h1 
          className="text-6xl font-bold tracking-tight select-none flex items-center"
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
      
      <div className="flex items-center justify-between mb-6">
        <div>
          <h2 className="text-2xl font-semibold">Batch Processing</h2>
          <p className="text-muted-foreground mt-1">
            Upload and process transaction batches
          </p>
        </div>
        <Button onClick={() => setUploadDialogOpen(true)}>
          <Plus className="h-4 w-4 mr-2" />
          New Batch
        </Button>
      </div>

      {isLoading ? (
        <div className="flex items-center justify-center py-12">
          <Loader2 className="h-8 w-8 animate-spin text-muted-foreground" />
        </div>
      ) : batchesList.length === 0 ? (
        <Card>
          <CardContent className="py-12 text-center">
            <FileText className="h-12 w-12 mx-auto text-muted-foreground mb-4" />
            <h3 className="text-lg font-semibold mb-2">No batches yet</h3>
            <p className="text-muted-foreground mb-4">
              Upload a CSV file to create your first batch
            </p>
            <Button onClick={() => setUploadDialogOpen(true)}>
              <Plus className="h-4 w-4 mr-2" />
              Create Batch
            </Button>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4">
          {batchesList.map((batch) => {
            const progress =
              batch.total_transactions > 0
                ? (batch.processed_transactions / batch.total_transactions) * 100
                : 0

            return (
              <Card
                key={batch.batch_id}
                className="cursor-pointer hover:shadow-md transition-shadow"
                onClick={() => navigate(`/batches/${batch.batch_id}`)}
              >
                <CardHeader>
                  <div className="flex items-start justify-between">
                    <div className="space-y-1">
                      <CardTitle className="text-lg">
                        {batch.batch_id.substring(0, 8)}...
                      </CardTitle>
                      <CardDescription>
                        {batch.total_transactions} transactions
                      </CardDescription>
                    </div>
                    {getStatusBadge(batch.status)}
                  </div>
                </CardHeader>
                <CardContent>
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-sm">
                      <span className="text-muted-foreground">Progress</span>
                      <span className="font-medium">
                        {batch.processed_transactions} / {batch.total_transactions} (
                        {progress.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="h-2 bg-secondary rounded-full overflow-hidden">
                      <div
                        className="h-full bg-primary transition-all duration-300"
                        style={{ width: `${progress}%` }}
                      />
                    </div>
                    {batch.created_at && (
                      <p className="text-xs text-muted-foreground mt-2">
                        Created: {new Date(batch.created_at).toLocaleString()}
                      </p>
                    )}
                  </div>
                </CardContent>
              </Card>
            )
          })}
        </div>
      )}

      {/* Upload Dialog */}
      {parsedData && (
      <ValidationPreview
          parseResult={parsedData}
        open={validationDialogOpen}
        onOpenChange={setValidationDialogOpen}
        onStartProcessing={handleStartProcessing}
      />
      )}

      {uploadDialogOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-background/80 backdrop-blur-sm p-4">
          <div className="bg-background border rounded-lg p-6 w-full max-w-2xl">
            <div className="flex items-center justify-between mb-4">
              <h2 className="text-xl font-semibold">Upload CSV File</h2>
              <Button
                variant="ghost"
                size="icon"
                onClick={() => setUploadDialogOpen(false)}
              >
                ×
              </Button>
            </div>
            <FileUploader onFileParsed={handleFileParsed} />
          </div>
        </div>
      )}
    </div>
  )
}

