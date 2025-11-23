import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { cn } from '@/lib/utils'

interface ReasonsListProps {
  reasons: string[]
  source?: string
}

export function ReasonsList({ reasons, source }: ReasonsListProps) {
  return (
    <Card>
      <CardHeader>
        <div className="flex items-center justify-between">
          <CardTitle className="text-lg">Reasons</CardTitle>
          {source && (
            <Badge variant="secondary" className="text-xs">
              {source}
            </Badge>
          )}
        </div>
        <CardDescription>
          Explanation for this classification
        </CardDescription>
      </CardHeader>
      <CardContent>
        <ul className="space-y-2">
          {reasons.map((reason, index) => (
            <li
              key={index}
              className={cn(
                'text-sm p-3 rounded-md border bg-muted/50',
                'hover:bg-muted transition-colors'
              )}
            >
              <span className="font-medium text-primary mr-2">#{index + 1}</span>
              <span className="text-foreground">{reason}</span>
            </li>
          ))}
        </ul>
      </CardContent>
    </Card>
  )
}

