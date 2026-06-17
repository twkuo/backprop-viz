import type { ReactNode } from 'react'
import type { Trace } from '../engine/trace'
import { formatNum, isPathological } from '../engine/format'
import { get, type Tensor } from '../engine/tensor'
import type { VisGraph } from '../graph/visTypes'
import type { EdgeDisplay } from '../state/selectors'
import { Chip, type ChipLine } from './Chip'

const HEAT_MAX_DIM = 8

function frob(t: Tensor): number {
  return Math.sqrt(t.data.reduce((s, v) => s + v * v, 0))
}

function numLine(prefix: string, v: number, cls: ChipLine['cls']): ChipLine {
  if (isPathological(v)) return { text: `${prefix} = ${formatNum(v)}`, cls: 't-warn' }
  return { text: `${prefix} = ${formatNum(v)}`, cls }
}

export interface EdgeChipsProps {
  visGraph: VisGraph
  trace: Trace
  display: Map<string, EdgeDisplay>
  pulsing: Set<string>
  related: Set<string> | null
  flashToken: number
  onHover(id: string | null): void
  onClick(id: string): void
}

/** All value/gradient chips, rendered above paths and nodes. */
export function EdgeChips({
  visGraph,
  trace,
  display,
  pulsing,
  related,
  flashToken,
  onHover,
  onClick,
}: EdgeChipsProps) {
  const chips: ReactNode[] = []
  const isNeuron = visGraph.view === 'neuron'

  for (const edge of visGraph.edges) {
    const d = display.get(edge.id)
    if (!d) continue
    const dimByHover = related !== null && !related.has(edge.id)
    if (dimByHover) continue
    if (
      visGraph.declutter &&
      edge.declutterable &&
      !(d.recent || pulsing.has(edge.id) || related?.has(edge.id))
    ) {
      continue
    }

    const value = trace.values.get(edge.irEdgeId)
    const grad = trace.grads.get(edge.irEdgeId)
    const cell = edge.cell ?? [0, 0]
    const scalar = isNeuron || (value !== undefined && value.data.length === 1)

    // --- neuron-view parameter chips combine value + gradient in one card ---
    if (isNeuron && edge.role === 'param') {
      if (!edge.valueAnchor || !d.showValue) continue
      const lines: ChipLine[] = [numLine(edge.name, get(value!, cell[0], cell[1]), 't-param')]
      if (d.showGrad && grad) {
        lines.push(numLine('∂', get(grad, cell[0], cell[1]), 't-grad'))
      }
      chips.push(
        <Chip
          key={`${edge.id}:pv:${flashToken}`}
          anchor={edge.valueAnchor}
          lines={lines}
          flash={flashToken > 0}
          revealIn={d.recent}
          hoverId={edge.id}
          onHover={onHover}
          onClick={onClick}
        />,
      )
      continue
    }

    // --- value chip ---
    if (edge.valueAnchor && d.showValue && value) {
      let lines: ChipLine[]
      let heat: Tensor | null = null
      if (scalar) {
        lines = [numLine(edge.name, get(value, cell[0], cell[1]), 't-value')]
      } else {
        lines = [{ text: `${edge.name}  [${value.shape[0]}×${value.shape[1]}]`, cls: 't-value' }]
        if (value.shape[0] <= HEAT_MAX_DIM && value.shape[1] <= HEAT_MAX_DIM) heat = value
        else lines.push({ text: `‖·‖ = ${formatNum(frob(value))}`, cls: 't-muted' })
      }
      const isParam = edge.role === 'param'
      chips.push(
        <Chip
          key={`${edge.id}:v${isParam ? `:${flashToken}` : ''}`}
          anchor={edge.valueAnchor}
          lines={lines}
          heat={heat}
          flash={isParam && flashToken > 0}
          hoverId={edge.id}
          onHover={onHover}
          onClick={onClick}
        />,
      )
    }

    // --- gradient chip ---
    if (edge.gradAnchor && d.showGrad && grad) {
      let lines: ChipLine[]
      let heat: Tensor | null = null
      let partial = false
      if (edge.gradMode === 'contribution') {
        lines = [numLine('w·δ', d.contribution ?? 0, 't-grad')]
      } else if (d.partial) {
        partial = true
        lines = [
          {
            text: `∂L/∂${edge.name} = ${formatNum(d.partial.runningTotal)} + …`,
            cls: 't-grad',
          },
        ]
      } else if (scalar) {
        lines = [numLine(`∂L/∂${edge.name}`, get(grad, cell[0], cell[1]), 't-grad')]
      } else {
        lines = [{ text: `∂L/∂${edge.name}  [${grad.shape[0]}×${grad.shape[1]}]`, cls: 't-grad' }]
        if (grad.shape[0] <= HEAT_MAX_DIM && grad.shape[1] <= HEAT_MAX_DIM) heat = grad
        else lines.push({ text: `‖·‖ = ${formatNum(frob(grad))}`, cls: 't-muted' })
      }
      chips.push(
        <Chip
          key={`${edge.id}:g`}
          anchor={edge.gradAnchor}
          lines={lines}
          heat={heat}
          partial={partial}
          revealIn={d.recent}
          hoverId={edge.id}
          onHover={onHover}
          onClick={onClick}
        />,
      )
    }
  }
  return <g className="chips">{chips}</g>
}
