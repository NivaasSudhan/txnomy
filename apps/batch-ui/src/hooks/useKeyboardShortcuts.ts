import { useEffect } from 'react'

interface KeyboardShortcutsOptions {
  onNext?: () => void
  onPrev?: () => void
  onAccept?: () => void
  onReject?: () => void
  onDeselect?: () => void
  onFocusCategory?: () => void
  enabled?: boolean
}

export function useKeyboardShortcuts({
  onNext,
  onPrev,
  onAccept,
  onReject,
  onDeselect,
  onFocusCategory,
  enabled = true,
}: KeyboardShortcutsOptions) {
  useEffect(() => {
    if (!enabled) return

    const handleKeyDown = (event: KeyboardEvent) => {
      // Don't trigger shortcuts when typing in inputs
      if (
        event.target instanceof HTMLInputElement ||
        event.target instanceof HTMLTextAreaElement ||
        event.target instanceof HTMLSelectElement
      ) {
        return
      }

      switch (event.key) {
        case 'ArrowDown':
          event.preventDefault()
          onNext?.()
          break
        case 'ArrowUp':
          event.preventDefault()
          onPrev?.()
          break
        case ' ':
          event.preventDefault()
          onAccept?.()
          break
        case 'r':
        case 'R':
          if (!event.metaKey && !event.ctrlKey) {
            event.preventDefault()
            onReject?.()
          }
          break
        case 'a':
        case 'A':
          if (!event.metaKey && !event.ctrlKey) {
            event.preventDefault()
            onAccept?.()
          }
          break
        case 'Escape':
          event.preventDefault()
          onDeselect?.()
          break
        case 'Enter':
          if (!event.metaKey && !event.ctrlKey) {
            event.preventDefault()
            onFocusCategory?.()
          }
          break
      }
    }

    window.addEventListener('keydown', handleKeyDown)

    return () => {
      window.removeEventListener('keydown', handleKeyDown)
    }
  }, [enabled, onNext, onPrev, onAccept, onReject, onDeselect, onFocusCategory])
}

