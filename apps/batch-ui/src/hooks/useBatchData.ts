/**
 * React Query hooks for batch data
 */

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import {
  submitBatch,
  getBatchStatus,
  getBatchResults,
  getBatchList,
  submitFeedback,
  getTaxonomyCategories,
  classifyTransaction,
} from '@/lib/api'
import type { FeedbackRequest } from '@/lib/types'

/**
 * Fetch all batches
 */
export function useBatchList(params?: {
  page?: number
  page_size?: number
  status?: string
}) {
  return useQuery({
    queryKey: ['batches', params],
    queryFn: () => getBatchList(params),
  })
}

/**
 * Poll batch status (updates every 3 seconds while processing)
 */
export function useBatchStatus(batchId: string, enabled: boolean = true) {
  return useQuery({
    queryKey: ['batch', batchId, 'status'],
    queryFn: () => getBatchStatus(batchId),
    enabled,
    refetchInterval: (query) => {
      const data = query.state.data
      if (!data) return false
      // Stop polling if completed or failed
      if (data.status === 'completed' || data.status === 'failed') {
        return false
      }
      // Poll every 3 seconds while processing
      return 3000
    },
  })
}

/**
 * Fetch batch results (from export endpoint - MVP path)
 */
export function useBatchResults(batchId: string, enabled: boolean = true) {
  return useQuery({
    queryKey: ['batch', batchId, 'results'],
    queryFn: () => getBatchResults(batchId, 'json'),
    enabled,
  })
}

/**
 * Submit batch mutation
 */
export function useSubmitBatch() {
  const queryClient = useQueryClient()
  
  return useMutation({
    mutationFn: (data: { transactions: Array<Record<string, any>> }) => 
      submitBatch(data.transactions),
    onSuccess: (data) => {
      // Invalidate batch list to show new batch
      queryClient.invalidateQueries({ queryKey: ['batches'] })
      // Prefetch batch status
      queryClient.prefetchQuery({
        queryKey: ['batch', data.batch_id, 'status'],
        queryFn: () => getBatchStatus(data.batch_id),
      })
    },
  })
}

/**
 * Submit feedback mutation
 */
export function useSubmitFeedback(batchId?: string) {
  const queryClient = useQueryClient()
  
  return useMutation({
    mutationFn: (data: FeedbackRequest) => submitFeedback(data),
    onSuccess: () => {
      // Invalidate batch results to show updated feedback
      queryClient.invalidateQueries({ queryKey: ['batch'] })
      // If batchId is provided, specifically refresh that batch's results
      if (batchId) {
        queryClient.invalidateQueries({ queryKey: ['batch', batchId, 'results'] })
        queryClient.invalidateQueries({ queryKey: ['batch', batchId, 'status'] })
      }
    },
  })
}

/**
 * Get taxonomy categories
 */
export function useTaxonomyCategories() {
  return useQuery({
    queryKey: ['taxonomy', 'categories'],
    queryFn: getTaxonomyCategories,
    staleTime: 1000 * 60 * 60, // Cache for 1 hour
  })
}

/**
 * Classify a single transaction
 */
export function useClassifyTransaction() {
  return useMutation({
    mutationFn: ({ transactionString, amount }: { transactionString: string; amount?: number }) =>
      classifyTransaction(transactionString, amount),
  })
}

