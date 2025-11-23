import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from '@/components/ui/select'
import type { TaxonomyCategory } from '@/lib/types'

interface CategorySelectorProps {
  value: string
  onValueChange: (value: string) => void
  categories: TaxonomyCategory[]
  className?: string
}

export function CategorySelector({
  value,
  onValueChange,
  categories,
  className,
}: CategorySelectorProps) {
  return (
    <Select value={value} onValueChange={onValueChange}>
      <SelectTrigger className={className}>
        <SelectValue placeholder="Select a category" />
      </SelectTrigger>
      <SelectContent>
        {categories.map((category) => (
          <SelectItem key={category.name} value={category.name}>
            {category.name}
            {category.description && (
              <span className="text-muted-foreground ml-2">
                - {category.description}
              </span>
            )}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

