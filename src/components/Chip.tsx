import { memo } from 'react'
import type { Tensor } from '../engine/tensor'
import type { Anchor } from '../graph/visTypes'
import { Heatmap, heatmapSize } from './Heatmap'

export interface ChipLine {
  text: string
  cls: 't-value' | 't-grad' | 't-param' | 't-muted' | 't-warn'
}

const LINE_H = 13
const PAD_X = 7
const PAD_Y = 4
const FONT_W = 6.35

function estWidth(text: string): number {
  return text.length * FONT_W + PAD_X * 2
}

export interface ChipProps {
  anchor: Anchor
  lines: ChipLine[]
  heat?: Tensor | null
  partial?: boolean
  flash?: boolean
  revealIn?: boolean
  hoverId: string
  onHover(id: string | null): void
  onClick(id: string): void
}

export const Chip = memo(function Chip({
  anchor,
  lines,
  heat,
  partial,
  flash,
  revealIn,
  hoverId,
  onHover,
  onClick,
}: ChipProps) {
  const heatDims = heat ? heatmapSize(heat) : null
  const w = Math.max(...lines.map((l) => estWidth(l.text)), heatDims ? heatDims.w + PAD_X * 2 : 0)
  const h = lines.length * LINE_H + PAD_Y * 2 + (heatDims ? heatDims.h + 4 : 0)

  let left = anchor.x - w / 2
  let top = anchor.y - h / 2
  if (anchor.place === 'above') top = anchor.y - h
  else if (anchor.place === 'below') top = anchor.y
  else if (anchor.place === 'left') left = anchor.x - w
  else if (anchor.place === 'right') left = anchor.x

  const cls = ['chip', partial ? 'partial' : '', flash ? 'flash' : '', revealIn ? 'reveal-in' : '']
    .filter(Boolean)
    .join(' ')

  return (
    <g
      className={cls}
      onMouseEnter={() => onHover(hoverId)}
      onMouseLeave={() => onHover(null)}
      onClick={(e) => {
        e.stopPropagation()
        onClick(hoverId)
      }}
    >
      <rect className="chip-bg" x={left} y={top} width={w} height={h} rx={5} />
      {lines.map((l, i) => (
        <text
          key={i}
          className={`chip-text ${l.cls}`}
          x={left + PAD_X}
          y={top + PAD_Y + i * LINE_H + LINE_H / 2}
        >
          {l.text}
        </text>
      ))}
      {heat && heatDims && (
        <g transform={`translate(${left + (w - heatDims.w) / 2}, ${top + PAD_Y + lines.length * LINE_H + 2})`}>
          <Heatmap t={heat} />
        </g>
      )}
    </g>
  )
})
