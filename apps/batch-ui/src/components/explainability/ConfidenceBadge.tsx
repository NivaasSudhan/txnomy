import { Badge } from '@/components/ui/badge'
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { cn } from '@/lib/utils'

interface ConfidenceBadgeProps {
  confidence: number
  source?: string
}

export function ConfidenceBadge({ confidence, source }: ConfidenceBadgeProps) {
  const getDecisionType = (conf: number): { label: string; variant: 'default' | 'secondary' | 'destructive' } => {
    if (conf >= 0.85) {
      return { label: 'AUTO', variant: 'default' as const }
    }
    if (conf >= 0.60) {
      return { label: 'SUGGEST', variant: 'secondary' as const }
    }
    return { label: 'ASK', variant: 'destructive' as const }
  }

  const getConfidenceColor = (conf: number) => {
    if (conf >= 0.85) return 'bg-green-600 hover:bg-green-700'
    if (conf >= 0.60) return 'bg-yellow-600 hover:bg-yellow-700'
    return 'bg-red-600 hover:bg-red-700'
  }

  const decision = getDecisionType(confidence)
  const percentage = (confidence * 100).toFixed(1)

  return (
    <TooltipProvider>
      <Tooltip>
        <TooltipTrigger asChild>
          <div className="flex flex-col items-end gap-2">
            <Badge
              className={cn('text-white', getConfidenceColor(confidence))}
            >
              {percentage}%
            </Badge>
            <Badge variant={decision.variant} className="text-xs">
              {decision.label}
            </Badge>
          </div>
        </TooltipTrigger>
        <TooltipContent>
          <div className="space-y-1">
            <p className="font-medium">Confidence: {percentage}%</p>
            {source && <p className="text-xs">Source: {source}</p>}
            <p className="text-xs">Decision: {decision.label}</p>
          </div>
        </TooltipContent>
      </Tooltip>
    </TooltipProvider>
  )
}

