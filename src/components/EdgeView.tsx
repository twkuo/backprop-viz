import { memo, useLayoutEffect, useRef } from 'react'
import type { VisEdge } from '../graph/visTypes'
import { pathRegistry } from '../anim/pathRegistry'

export interface EdgePathProps {
  edge: VisEdge
  energized: 'f' | 'b' | null
  dim: boolean
  highlighted: boolean
  onHover(id: string | null): void
  onClick(id: string): void
}

export const EdgePath = memo(function EdgePath({
  edge,
  energized,
  dim,
  highlighted,
  onHover,
  onClick,
}: EdgePathProps) {
  const ref = useRef<SVGPathElement>(null)

  useLayoutEffect(() => {
    if (ref.current) pathRegistry.register(edge.id, ref.current)
    return () => pathRegistry.unregister(edge.id)
  }, [edge])

  const cls = [
    'edge',
    `edge-${edge.role}`,
    energized ? `energized-${energized}` : '',
    highlighted ? 'hl' : '',
    dim && !highlighted ? 'dim' : '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <g>
      <path
        ref={ref}
        d={edge.d}
        className={cls}
        markerEnd={`url(#m-${edge.role === 'param' ? 'param' : 'data'})`}
      />
      <path
        d={edge.d}
        className="edge-hit"
        onMouseEnter={() => onHover(edge.id)}
        onMouseLeave={() => onHover(null)}
        onClick={(e) => {
          e.stopPropagation()
          onClick(edge.id)
        }}
      />
    </g>
  )
})
