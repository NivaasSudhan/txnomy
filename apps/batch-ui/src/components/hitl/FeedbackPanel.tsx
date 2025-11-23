import { useState } from 'react'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Label } from '@/components/ui/label'
import { Textarea } from '@/components/ui/textarea'
import { CategorySelector } from './CategorySelector'
import { useSubmitFeedback, useTaxonomyCategories } from '@/hooks/useBatchData'
import { useToast } from '@/components/ui/use-toast'
import { CheckCircle2, XCircle, Loader2 } from 'lucide-react'
import type { Transaction } from '@/lib/types'

interface FeedbackPanelProps {
  transaction: Transaction
  batchId?: string
  onFeedbackSubmitted?: (updatedCategory?: string) => void
}

export function FeedbackPanel({ transaction, batchId, onFeedbackSubmitted }: FeedbackPanelProps) {
  const { toast } = useToast()
  const [accepted, setAccepted] = useState<boolean | null>(null)
  const [showCorrectionForm, setShowCorrectionForm] = useState(false)
  const [correctedCategory, setCorrectedCategory] = useState<string | null>(null)
  const [comment, setComment] = useState('')
  const [isSubmitted, setIsSubmitted] = useState(false)

  const { data: categories } = useTaxonomyCategories()
  const submitFeedback = useSubmitFeedback(batchId)

  const handleAccept = async () => {
    setAccepted(true)
    setShowCorrectionForm(false)
    try {
      // Generate transaction_id if not present
      const transactionId = transaction.id || `txn_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
      
      await submitFeedback.mutateAsync({
        transaction_id: transactionId,
        predicted_category: transaction.category,
        corrected_category: null,
        confidence: transaction.confidence,
        accepted: true,
        transaction_string: transaction.transaction_string,
      })
      setIsSubmitted(true)
      toast({
        title: 'Feedback submitted',
        description: 'Thank you for your feedback. The classification has been accepted.',
      })
      // Notify parent to update transaction
      onFeedbackSubmitted?.()
    } catch (error: any) {
      toast({
        title: 'Failed to submit feedback',
        description: error.message || 'An error occurred',
        variant: 'destructive',
      })
      setAccepted(null)
      setIsSubmitted(false)
    }
  }

  const handleCorrectClick = () => {
    // First click: Show the correction form
    if (!showCorrectionForm) {
      setShowCorrectionForm(true)
      setAccepted(null)
      return
    }
    
    // Second click: Submit the correction
    if (!correctedCategory) {
      toast({
        title: 'Category required',
        description: 'Please select a corrected category',
        variant: 'destructive',
      })
      return
    }

    setAccepted(false)
    handleSubmitCorrection()
  }

  const handleSubmitCorrection = async () => {
    try {
      // Generate transaction_id if not present
      const transactionId = transaction.id || `txn_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
      
      await submitFeedback.mutateAsync({
        transaction_id: transactionId,
        predicted_category: transaction.category,
        corrected_category: correctedCategory!,
        confidence: transaction.confidence,
        accepted: false,
        transaction_string: transaction.transaction_string,
      })
      setIsSubmitted(true)
      toast({
        title: 'Feedback submitted',
        description: `Thank you for your correction. Category updated to "${correctedCategory}".`,
      })
      // Notify parent to update transaction with new category
      onFeedbackSubmitted?.(correctedCategory!)
      // Don't reset - keep submitted state visible
    } catch (error: any) {
      toast({
        title: 'Failed to submit feedback',
        description: error.message || 'An error occurred',
        variant: 'destructive',
      })
      setAccepted(null)
      setIsSubmitted(false)
    }
  }

  const isSubmitting = submitFeedback.isPending
  // Disable buttons if feedback has been submitted
  const buttonsDisabled = isSubmitting || isSubmitted

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-lg">Feedback</CardTitle>
        <CardDescription>
          Accept or correct this classification
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        {isSubmitted ? (
          <div className="text-center py-4 space-y-3">
            <CheckCircle2 className="h-12 w-12 text-green-600 mx-auto mb-2" />
            <p className="text-sm font-medium text-green-600">Feedback submitted successfully!</p>
            {correctedCategory && (
              <p className="text-sm font-medium">
                Category updated to: <span className="font-bold">{correctedCategory}</span>
              </p>
            )}
            <p className="text-xs text-muted-foreground mt-1">
              The system will learn from your feedback. Buttons are disabled to prevent duplicate submissions.
            </p>
          </div>
        ) : (
          <>
            <div className="flex gap-2">
              <Button
                variant={accepted === true ? 'default' : 'outline'}
                onClick={handleAccept}
                disabled={buttonsDisabled || showCorrectionForm}
                className="flex-1"
              >
                {isSubmitting && accepted === true ? (
                  <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-4 w-4 mr-2" />
                )}
                Accept
              </Button>
              <Button
                variant={showCorrectionForm ? 'destructive' : 'outline'}
                onClick={handleCorrectClick}
                disabled={buttonsDisabled || accepted === true}
                className="flex-1"
              >
                {isSubmitting && accepted === false ? (
                  <Loader2 className="h-4 w-4 mr-2 animate-spin" />
                ) : (
                  <XCircle className="h-4 w-4 mr-2" />
                )}
                {showCorrectionForm ? 'Submit Correction' : 'Correct'}
              </Button>
            </div>

            {showCorrectionForm && (
              <div className="space-y-3 pt-2 border-t animate-in slide-in-from-top-2">
                <div>
                  <Label htmlFor="corrected-category">Select Corrected Category *</Label>
                  <CategorySelector
                    value={correctedCategory || ''}
                    onValueChange={setCorrectedCategory}
                    categories={categories || []}
                    className="mt-1"
                  />
                  <p className="text-xs text-muted-foreground mt-1">
                    Choose the correct category for this transaction
                  </p>
                </div>
                <div>
                  <Label htmlFor="comment">Comment (Optional)</Label>
                  <Textarea
                    id="comment"
                    value={comment}
                    onChange={(e) => setComment(e.target.value)}
                    placeholder="Add any notes about this correction..."
                    className="mt-1"
                    rows={3}
                  />
                </div>
              </div>
            )}
          </>
        )}
      </CardContent>
    </Card>
  )
}

