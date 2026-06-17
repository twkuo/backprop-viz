import type { GraphIR } from '../engine/graphIR'
import { layerOutputEdge } from '../engine/graphIR'
import { maxAbs, type Tensor } from '../engine/tensor'
import { aggregateParamGrads, type Network } from '../engine/network'
import type { AnimMode, RevealPartial, TimelineStep } from '../graph/timeline'
import type { RevealState } from './store'
import type { VisGraph } from '../graph/visTypes'

export interface EdgeDisplay {
  showValue: boolean
  showGrad: boolean
  /** Set while the accumulated gradient is still partial (more contributions coming). */
  partial: RevealPartial | null
  /** Branch-edge contribution value (gradMode 'contribution'). */
  contribution: number | null
  /** Revealed within the last 2 completed steps — kept visible under declutter. */
  recent: boolean
}

const HIDDEN: EdgeDisplay = {
  showValue: false,
  showGrad: false,
  partial: null,
  contribution: null,
  recent: false,
}

/**
 * Pure derivation of what every edge shows. In idle (no animation running) the
 * display is governed by `reveal` — a freshly built network reveals nothing
 * (topology only) until the user runs a pass. During an animation the
 * progressive timeline reveals take over.
 */
export function computeDisplay(
  visGraph: VisGraph,
  ir: GraphIR,
  timeline: TimelineStep[],
  completedSteps: number,
  mode: AnimMode,
  reveal: RevealState,
): Map<string, EdgeDisplay> {
  const display = new Map<string, EdgeDisplay>()
  const idle = mode === 'idle'
  // forward/full reveal values progressively (start hidden); backward shows the
  // forward values as substrate; idle follows the reveal flag.
  const valuesAllVisible = idle ? reveal.values : mode === 'backward'
  const gradsAllVisible = idle && reveal.grads

  for (const edge of visGraph.edges) {
    const irEdge = ir.edges.get(edge.irEdgeId)!
    const isSource = irEdge.from.startsWith('src:')
    display.set(edge.id, {
      ...HIDDEN,
      // sources (x, W, b, y) appear as soon as any pass is running; idle hides them too
      showValue: valuesAllVisible || (!idle && isSource),
      showGrad:
        gradsAllVisible && edge.role !== 'target' && edge.gradMode === 'full',
    })
  }

  for (let i = 0; i < Math.min(completedSteps, timeline.length); i++) {
    const recent = i >= completedSteps - 2
    for (const r of timeline[i].reveals) {
      const d = display.get(r.visEdgeId)
      if (!d) continue
      const next: EdgeDisplay = { ...d, recent: d.recent || recent }
      if (r.kind === 'value') next.showValue = true
      else {
        next.showGrad = true
        if (r.partial) next.partial = r.partial.isFinal ? null : r.partial
        if (r.contribution !== undefined) next.contribution = r.contribution
      }
      display.set(r.visEdgeId, next)
    }
  }
  return display
}

export interface DivergenceInfo {
  loss: number
  /** True when the loss itself crossed the threshold. */
  lossOverflow: boolean
  /** The parameter whose VALUE overflowed (null if none did — loss alone tripped it). */
  worstParam: { id: string; value: number } | null
  /** The parameter with the largest |gradient| — the partial derivative that blew up. */
  worstGrad: { id: string; value: number } | null
}

/** Diagnose where a diverged step broke, for the banner. Mirrors paramsDiverged. */
export function describeDivergence(
  ir: GraphIR,
  net: Network,
  grads: Map<string, Tensor>,
  loss: number,
): DivergenceInfo {
  let worstParam: { id: string; value: number } | null = null
  let worstGrad: { id: string; value: number } | null = null
  const worse = (
    cur: { id: string; value: number } | null,
    id: string,
    v: number,
  ): { id: string; value: number } | null =>
    !cur || !Number.isFinite(v) || v > cur.value ? { id, value: v } : cur

  // grads are keyed per edge; aggregate to per-parameter totals (shared RNN weights)
  const totals = aggregateParamGrads(ir, grads)
  for (const [id, p] of net.params) {
    const v = maxAbs(p)
    if (!Number.isFinite(v) || v > 1e6) worstParam = worse(worstParam, id, v)
    const g = totals.get(id)
    if (g) worstGrad = worse(worstGrad, id, maxAbs(g))
  }
  return {
    loss,
    lossOverflow: !Number.isFinite(loss) || Math.abs(loss) > 1e6,
    worstParam,
    worstGrad,
  }
}

/** The step to feature in the side panel / focus glow. */
export function activeStepIndex(
  timeline: TimelineStep[],
  completedSteps: number,
  playing: boolean,
): number {
  if (timeline.length === 0) return -1
  if (playing) return Math.min(completedSteps, timeline.length - 1)
  return completedSteps - 1
}

/**
 * Elements related to a hovered/pinned element, for co-highlighting:
 * a node highlights its incident edges; a weight edge highlights the data
 * edge it multiplies (and vice versa).
 */
export function relatedIds(visGraph: VisGraph, ir: GraphIR, id: string): Set<string> {
  const out = new Set<string>([id])
  const node = visGraph.nodeById.get(id)
  if (node) {
    for (const e of visGraph.edges) {
      if (e.from === id || e.to === id) {
        out.add(e.id)
        out.add(e.from)
        out.add(e.to)
      }
    }
    return out
  }
  const edge = visGraph.edgeById.get(id)
  if (!edge) return out
  out.add(edge.from)
  out.add(edge.to)
  if (visGraph.view === 'neuron' && edge.cell) {
    const irEdge = ir.edges.get(edge.irEdgeId)!
    // weight w_ji ↔ data edge a_i → Σ_j
    if (edge.role === 'param' && irEdge.id.startsWith('W')) {
      const l = irEdge.layer
      const [j, i] = edge.cell
      const srcEdgeId = layerOutputEdge(ir, l - 1)
      const fork = ir.layerSizes[l] > 1
      out.add(fork ? `${srcEdgeId}@${i},0->${j}` : `${srcEdgeId}@${i},0`)
      out.add(`${srcEdgeId}@${i},0`)
    } else if (edge.role === 'data' && edge.branchTo !== undefined) {
      const consumer = visGraph.nodeById.get(edge.to)
      if (consumer?.neuron) {
        const [i] = edge.cell
        out.add(`W${consumer.neuron.layer}@${consumer.neuron.index},${i}`)
      }
    }
  }
  return out
}
