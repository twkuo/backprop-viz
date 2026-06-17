import type { GraphIR } from '../engine/graphIR'
import { layerOutputEdge, layerPreActEdge, numLayers } from '../engine/graphIR'
import type { Trace } from '../engine/trace'
import { toSub } from '../engine/format'
import type { ViewKind } from './visTypes'
import {
  explainActBackwardNeuron,
  explainActForwardNeuron,
  explainLossBackward,
  explainLossForward,
  explainSeed,
  explainSumBackwardNeuron,
  explainSumForwardNeuron,
  explainTensorBackward,
  explainTensorForward,
  sumForwardData,
  type Explanation,
} from './explain'

export type AnimMode = 'idle' | 'forward' | 'backward' | 'full'

export interface PulseSpec {
  visEdgeId: string
  reverse: boolean
}

export interface RevealPartial {
  contribution: number
  runningTotal: number
  isFinal: boolean
}

export interface Reveal {
  visEdgeId: string
  kind: 'value' | 'grad'
  partial?: RevealPartial
  /** For branch edges: the single contribution w·δ flowing along this fork. */
  contribution?: number
}

export interface TimelineStep {
  id: string
  direction: 'forward' | 'backward'
  focusNodeId: string | null
  pulses: PulseSpec[]
  reveals: Reveal[]
  explanation: Explanation
  durationMs: number
}

const FORWARD_MS = 700
const BACKWARD_MS = 1000

export function buildTimeline(
  ir: GraphIR,
  trace: Trace,
  view: ViewKind,
  mode: AnimMode,
): TimelineStep[] {
  let steps: TimelineStep[] = []
  if (mode === 'idle') return steps
  if (mode === 'forward' || mode === 'full') {
    steps = steps.concat(view === 'layer' ? layerForward(ir, trace) : neuronForward(ir, trace))
  }
  if (mode === 'backward' || mode === 'full') {
    steps = steps.concat(view === 'layer' ? layerBackward(ir, trace) : neuronBackward(ir, trace))
  }
  return steps.map((s, i) => ({ ...s, id: `${mode}:${i}` }))
}

// ---------------------------------------------------------------------------
// Layer view
// ---------------------------------------------------------------------------

function layerForward(ir: GraphIR, trace: Trace): TimelineStep[] {
  return ir.topoOrder.map((opId) => {
    const op = ir.nodes.get(opId)!
    return {
      id: '',
      direction: 'forward' as const,
      focusNodeId: opId,
      pulses: op.inputs.map((e) => ({ visEdgeId: e, reverse: false })),
      reveals: op.outputs.map((e) => ({ visEdgeId: e, kind: 'value' as const })),
      explanation: explainTensorForward(ir, trace, opId),
      durationMs: FORWARD_MS,
    }
  })
}

function layerBackward(ir: GraphIR, trace: Trace): TimelineStep[] {
  return trace.events.map((ev) => {
    const base = {
      id: '',
      direction: 'backward' as const,
      pulses: [{ visEdgeId: ev.targetEdgeId, reverse: true }],
      reveals: [{ visEdgeId: ev.targetEdgeId, kind: 'grad' as const }],
      durationMs: BACKWARD_MS,
    }
    if (ev.kind === 'seed') {
      return { ...base, focusNodeId: 'sink:L', explanation: explainSeed() }
    }
    if (ev.kind === 'loss-input') {
      return { ...base, focusNodeId: ev.opId, explanation: explainLossBackward(ir, trace) }
    }
    return {
      ...base,
      focusNodeId: ev.opId,
      explanation: explainTensorBackward(ir, trace, ev.kind, ev.opId, ev.targetEdgeId, ev.upstreamEdgeId),
    }
  })
}

// ---------------------------------------------------------------------------
// Neuron view
// ---------------------------------------------------------------------------

/** Vis id of the scalar main edge for component i of a data edge. */
const mainEdge = (irEdgeId: string, i: number) => `${irEdgeId}@${i},0`
/** Vis id of the branch edge i→Σj; falls back to the main edge when there is no fork. */
const branchEdge = (irEdgeId: string, i: number, j: number, hasFork: boolean) =>
  hasFork ? `${irEdgeId}@${i},0->${j}` : `${irEdgeId}@${i},0`

function neuronForward(ir: GraphIR, trace: Trace): TimelineStep[] {
  const steps: TimelineStep[] = []
  const L = numLayers(ir)
  const sizes = ir.layerSizes
  for (let l = 1; l <= L; l++) {
    const nIn = sizes[l - 1]
    const nOut = sizes[l]
    const srcEdgeId = layerOutputEdge(ir, l - 1)
    const preActEdgeId = layerPreActEdge(ir, l)
    const hasFork = nOut > 1
    const actNode = ir.nodes.get(`act${l}`)
    const isOutputLayer = l === L
    for (let j = 0; j < nOut; j++) {
      const pulses: PulseSpec[] = []
      for (let i = 0; i < nIn; i++) {
        pulses.push({ visEdgeId: branchEdge(srcEdgeId, i, j, hasFork), reverse: false })
        if (hasFork) pulses.push({ visEdgeId: mainEdge(srcEdgeId, i), reverse: false })
        pulses.push({ visEdgeId: `W${l}@${j},${i}`, reverse: false })
      }
      pulses.push({ visEdgeId: `b${l}@${j},0`, reverse: false })
      steps.push({
        id: '',
        direction: 'forward',
        focusNodeId: `sum:${l}:${j}`,
        pulses,
        reveals: [{ visEdgeId: mainEdge(preActEdgeId, j), kind: 'value' }],
        explanation: explainSumForwardNeuron(sumForwardData(ir, trace, l, j)),
        durationMs: FORWARD_MS,
      })
    }
    if (actNode) {
      const outEdgeId = layerOutputEdge(ir, l)
      const kind = actNode.meta!.activation!
      for (let j = 0; j < nOut; j++) {
        steps.push({
          id: '',
          direction: 'forward',
          focusNodeId: `act:${l}:${j}`,
          pulses: [{ visEdgeId: mainEdge(preActEdgeId, j), reverse: false }],
          reveals: [{ visEdgeId: mainEdge(outEdgeId, j), kind: 'value' }],
          explanation: explainActForwardNeuron(
            l,
            j,
            kind,
            trace.values.get(preActEdgeId)!.data[j],
            trace.values.get(outEdgeId)!.data[j],
            isOutputLayer,
          ),
          durationMs: FORWARD_MS,
        })
      }
    }
  }
  steps.push({
    id: '',
    direction: 'forward',
    focusNodeId: 'loss',
    pulses: [
      { visEdgeId: 'Yhat@0,0', reverse: false },
      { visEdgeId: 'Y@0,0', reverse: false },
    ],
    reveals: [{ visEdgeId: 'L@0,0', kind: 'value' }],
    explanation: explainLossForward(ir, trace),
    durationMs: FORWARD_MS,
  })
  return steps
}

function neuronBackward(ir: GraphIR, trace: Trace): TimelineStep[] {
  const steps: TimelineStep[] = []
  const sizes = ir.layerSizes
  const events = trace.events
  for (let e = 0; e < events.length; e++) {
    const ev = events[e]
    switch (ev.kind) {
      case 'seed':
        steps.push({
          id: '',
          direction: 'backward',
          focusNodeId: 'sink:L',
          pulses: [{ visEdgeId: 'L@0,0', reverse: true }],
          reveals: [{ visEdgeId: 'L@0,0', kind: 'grad' }],
          explanation: explainSeed(),
          durationMs: BACKWARD_MS * 0.8,
        })
        break
      case 'loss-input':
        steps.push({
          id: '',
          direction: 'backward',
          focusNodeId: 'loss',
          pulses: [{ visEdgeId: 'Yhat@0,0', reverse: true }],
          reveals: [{ visEdgeId: 'Yhat@0,0', kind: 'grad' }],
          explanation: explainLossBackward(ir, trace),
          durationMs: BACKWARD_MS,
        })
        break
      case 'act-input': {
        const op = ir.nodes.get(ev.opId)!
        const l = op.layer
        const n = sizes[l]
        const kind = op.meta!.activation!
        for (let j = 0; j < n; j++) {
          steps.push({
            id: '',
            direction: 'backward',
            focusNodeId: `act:${l}:${j}`,
            pulses: [{ visEdgeId: mainEdge(ev.targetEdgeId, j), reverse: true }],
            reveals: [{ visEdgeId: mainEdge(ev.targetEdgeId, j), kind: 'grad' }],
            explanation: explainActBackwardNeuron(
              ir,
              trace,
              l,
              j,
              kind,
              ev.upstreamEdgeId,
              ev.targetEdgeId,
            ),
            durationMs: BACKWARD_MS,
          })
        }
        break
      }
      case 'bias-param': {
        // Fuse {bias-param, bias-pass, matmul-param, matmul-pass} into per-neuron Σ steps.
        const op = ir.nodes.get(ev.opId)!
        const l = op.layer
        const nOut = sizes[l]
        const nIn = sizes[l - 1]
        const srcEdgeId = layerOutputEdge(ir, l - 1)
        const preActEdgeId = layerPreActEdge(ir, l)
        const hasFork = nOut > 1
        const isOutputLinear = preActEdgeId === 'Yhat'
        const W = trace.values.get(`W${l}`)!
        const aVals = trace.values.get(srcEdgeId)!
        const delta = trace.grads.get(preActEdgeId)!
        const bGrad = trace.grads.get(`b${l}`)!
        const wGrad = trace.grads.get(`W${l}`)!
        const running = new Array<number>(nIn).fill(0)
        for (let j = 0; j < nOut; j++) {
          const isLast = j === nOut - 1
          const pulses: PulseSpec[] = [{ visEdgeId: `b${l}@${j},0`, reverse: true }]
          const reveals: Reveal[] = [{ visEdgeId: `b${l}@${j},0`, kind: 'grad' }]
          const weights: {
            i: number
            w: number
            a: number
            wGrad: number
            contribution: number
            runningTotal: number
          }[] = []
          for (let i = 0; i < nIn; i++) {
            const w = W.data[j * nIn + i]
            const contribution = w * delta.data[j]
            running[i] += contribution
            pulses.push({ visEdgeId: `W${l}@${j},${i}`, reverse: true })
            pulses.push({ visEdgeId: branchEdge(srcEdgeId, i, j, hasFork), reverse: true })
            if (hasFork && isLast) pulses.push({ visEdgeId: mainEdge(srcEdgeId, i), reverse: true })
            reveals.push({ visEdgeId: `W${l}@${j},${i}`, kind: 'grad' })
            if (hasFork) {
              reveals.push({
                visEdgeId: branchEdge(srcEdgeId, i, j, hasFork),
                kind: 'grad',
                contribution,
              })
            }
            reveals.push({
              visEdgeId: mainEdge(srcEdgeId, i),
              kind: 'grad',
              partial: { contribution, runningTotal: running[i], isFinal: isLast },
            })
            weights.push({
              i,
              w,
              a: aVals.data[i],
              wGrad: wGrad.data[j * nIn + i],
              contribution,
              runningTotal: running[i],
            })
          }
          steps.push({
            id: '',
            direction: 'backward',
            focusNodeId: `sum:${l}:${j}`,
            pulses,
            reveals,
            explanation: explainSumBackwardNeuron({
              l,
              j,
              delta: delta.data[j],
              deltaSym: isOutputLinear ? 'ŷ' : `z${toSub(j + 1)}`,
              bGrad: bGrad.data[j],
              weights,
              inSym: (i) => (l === 1 ? `x${toSub(i + 1)}` : `a${toSub(i + 1)}`),
              isLastNeuron: isLast,
            }),
            durationMs: BACKWARD_MS * 1.15,
          })
        }
        // skip the bias-pass / matmul-param / matmul-pass events of this layer
        while (e + 1 < events.length && ['bias-pass', 'matmul-param', 'matmul-pass'].includes(events[e + 1].kind)) {
          e++
        }
        break
      }
      default:
        throw new Error(`neuronBackward: unexpected event ${ev.kind}`)
    }
  }
  return steps
}
