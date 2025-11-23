import { useMemo } from 'react'
import Papa from 'papaparse'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { Button } from '@/components/ui/button'
import { AlertCircle, CheckCircle2 } from 'lucide-react'
import { cn } from '@/lib/utils'

interface ValidationPreviewProps {
  parseResult: Papa.ParseResult<any> | null
  open: boolean
  onOpenChange: (open: boolean) => void
  onStartProcessing: (data: any[]) => void
}

export function ValidationPreview({
  parseResult,
  open,
  onOpenChange,
  onStartProcessing,
}: ValidationPreviewProps) {
  const validation = useMemo(() => {
    if (!parseResult) {
      return {
        valid: false,
        error: 'No data to validate',
        lineNumber: null,
        rawContent: null,
      }
    }
    
    if (!parseResult.data || parseResult.data.length === 0) {
      return {
        valid: false,
        error: 'File is empty',
        lineNumber: null,
        rawContent: null,
      }
    }

    const headers = parseResult.meta.fields || []
    const headerCount = headers.length

    // Check if all rows have the same column count as headers
    for (let i = 0; i < parseResult.data.length; i++) {
      const row = parseResult.data[i]
      const rowValues = Object.values(row).filter(v => v !== undefined && v !== '')
      const rowColumnCount = rowValues.length

      if (rowColumnCount !== headerCount) {
        return {
          valid: false,
          error: `Row ${i + 2} has ${rowColumnCount} columns, expected ${headerCount}`,
          lineNumber: i + 2, // +2 because line 1 is header, and array is 0-indexed
          rawContent: JSON.stringify(row, null, 2),
        }
      }
    }

    // Check for parse errors
    if (parseResult.errors.length > 0) {
      const firstError = parseResult.errors[0]
      return {
        valid: false,
        error: firstError.message || 'Parse error',
        lineNumber: firstError.row ? firstError.row + 2 : null,
        rawContent: firstError.row ? JSON.stringify(parseResult.data[firstError.row], null, 2) : null,
      }
    }

    return {
      valid: true,
      error: null,
      lineNumber: null,
      rawContent: null,
    }
  }, [parseResult])

  const handleStart = () => {
    if (validation.valid && parseResult?.data) {
      onStartProcessing(parseResult.data)
      onOpenChange(false)
    }
  }

  const previewData = useMemo(() => {
    if (!parseResult?.data) return []
    return parseResult.data.slice(0, 5)
  }, [parseResult?.data])

  const headers = parseResult?.meta?.fields || []

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-4xl max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>CSV Validation Preview</DialogTitle>
          <DialogDescription>
            Found {parseResult?.data?.length || 0} rows
          </DialogDescription>
        </DialogHeader>

        {validation.valid ? (
          <div className="space-y-4">
            <div className="flex items-center gap-2 text-green-600">
              <CheckCircle2 className="h-5 w-5" />
              <span className="font-medium">File is valid</span>
            </div>

            <div className="border rounded-md overflow-hidden">
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="bg-muted">
                    <tr>
                      {headers.map((header, idx) => (
                        <th
                          key={idx}
                          className="px-4 py-2 text-left font-medium border-b"
                        >
                          {header}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {previewData.map((row, rowIdx) => (
                      <tr
                        key={rowIdx}
                        className={cn(
                          'border-b',
                          rowIdx % 2 === 0 ? 'bg-background' : 'bg-muted/30'
                        )}
                      >
                        {headers.map((header, colIdx) => (
                          <td
                            key={colIdx}
                            className="px-4 py-2 border-r last:border-r-0"
                          >
                            {String(row[header] || '')}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {parseResult?.data && parseResult.data.length > 5 && (
              <p className="text-sm text-muted-foreground">
                Showing first 5 rows of {parseResult.data.length} total rows
              </p>
            )}
          </div>
        ) : (
          <div className="space-y-4">
            <div className="flex items-center gap-2 text-destructive">
              <AlertCircle className="h-5 w-5" />
              <span className="font-medium">Critical Error</span>
            </div>

            <div className="bg-destructive/10 border border-destructive/20 rounded-md p-4">
              <p className="font-medium mb-2">Validation failed:</p>
              <p className="text-sm">{validation.error}</p>
              {validation.lineNumber && (
                <p className="text-sm mt-2">
                  Line number: <span className="font-mono">{validation.lineNumber}</span>
                </p>
              )}
              {validation.rawContent && (
                <div className="mt-4">
                  <p className="text-sm font-medium mb-2">Raw content:</p>
                  <pre className="bg-background border rounded-md p-3 text-xs overflow-x-auto">
                    {validation.rawContent}
                  </pre>
                </div>
              )}
            </div>
          </div>
        )}

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          {validation.valid && (
            <Button onClick={handleStart}>
              Start Processing
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

