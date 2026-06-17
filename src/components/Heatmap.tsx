import { memo } from 'react'
import type { Tensor } from '../engine/tensor'
import { maxAbs } from '../engine/tensor'

/** Tiny diverging heatmap: blue = positive, orange = negative, gray = 0. */
export const Heatmap = memo(function Heatmap({
  t,
  cell = 9,
}: {
  t: Tensor
  cell?: number
}) {
  const [rows, cols] = t.shape
  const max = maxAbs(t) || 1
  const rects = []
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = t.data[r * cols + c]
      const a = Math.min(1, Math.abs(v) / max)
      const fill =
        v === 0
          ? '#eef1f6'
          : v > 0
            ? `rgba(37, 99, 235, ${0.12 + 0.88 * a})`
            : `rgba(234, 88, 12, ${0.12 + 0.88 * a})`
      rects.push(
        <rect
          key={`${r}-${c}`}
          x={c * cell}
          y={r * cell}
          width={cell - 1}
          height={cell - 1}
          rx={1.5}
          fill={fill}
        />,
      )
    }
  }
  return <g>{rects}</g>
})

export function heatmapSize(t: Tensor, cell = 9): { w: number; h: number } {
  return { w: t.shape[1] * cell, h: t.shape[0] * cell }
}
