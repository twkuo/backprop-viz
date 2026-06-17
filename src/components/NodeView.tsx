import { memo } from 'react'
import type { VisNode } from '../graph/visTypes'

export interface NodeViewProps {
  node: VisNode
  focus: boolean
  dim: boolean
  highlighted: boolean
  onHover(id: string | null): void
  onClick(id: string): void
}

export const NodeView = memo(function NodeView({
  node,
  focus,
  dim,
  highlighted,
  onHover,
  onClick,
}: NodeViewProps) {
  const cls = [
    'node',
    node.kind === 'junction' ? 'junction' : '',
    node.kind === 'stub' && node.role ? `stub-${node.role}` : '',
    focus ? 'focus' : '',
    dim && !highlighted ? 'dim' : '',
  ]
    .filter(Boolean)
    .join(' ')

  let shape
  if (node.shape === 'rect' || node.shape === 'square') {
    shape = (
      <rect
        className="node-shape"
        x={node.x - node.w / 2}
        y={node.y - node.h / 2}
        width={node.w}
        height={node.h}
        rx={node.shape === 'square' ? 5 : 10}
      />
    )
  } else {
    shape = <circle className="node-shape" cx={node.x} cy={node.y} r={node.w / 2} />
  }

  return (
    <g
      className={cls}
      onMouseEnter={() => onHover(node.id)}
      onMouseLeave={() => onHover(null)}
      onClick={(e) => {
        e.stopPropagation()
        onClick(node.id)
      }}
    >
      {shape}
      {node.label && (
        <text className="node-label" x={node.x} y={node.y + 0.5} fontSize={node.w < 36 ? 11.5 : 13}>
          {node.label}
        </text>
      )}
    </g>
  )
})
