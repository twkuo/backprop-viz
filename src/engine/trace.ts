import type { GraphIR } from './graphIR'
import { layerPreActEdge } from './graphIR'
import type { Network } from './network'
import type { Sample } from './forward'
import type { TensorEvent } from './backward'
import type { Tensor } from './tensor'
import { runForward } from './forward'
import { runBackward } from './backward'
import { maxAbs } from './tensor'

/** Everything recorded for one (weights, sample) pair. The IR itself stays immutable. */
export interface Trace {
  values: Map<string, Tensor>
  grads: Map<string, Tensor>
  events: TensorEvent[]
  loss: number
}

export function computeTrace(ir: GraphIR, net: Network, sample: Sample): Trace {
  const { values, loss } = runForward(ir, net, sample)
  const { grads, events } = runBackward(ir, values)
  return { values, grads, events, loss }
}

/** Loss of every sample at the current weights (forward only). */
export function perSampleLosses(ir: GraphIR, net: Network, samples: Sample[]): number[] {
  return samples.map((s) => runForward(ir, net, s).loss)
}

/**
 * Norm of the back-propagated error signal δˡ = ∂L/∂zˡ at each layer's
 * pre-activation, in input→output order. This is the quantity the chain rule
 * multiplies layer to layer: a staircase shrinking toward the input = vanishing
 * gradients, growing toward the input = exploding. (Unlike ‖∂L/∂Wˡ‖, it isn't
 * contaminated by the forward activations also growing with large weights.)
 */
export function layerSignalNorms(
  ir: GraphIR,
  grads: Map<string, Tensor>,
): { layer: number; norm: number }[] {
  const L = ir.layerSizes.length - 1
  const out: { layer: number; norm: number }[] = []
  for (let l = 1; l <= L; l++) {
    const g = grads.get(layerPreActEdge(ir, l))
    if (!g) continue
    out.push({ layer: l, norm: Math.sqrt(g.data.reduce((s, v) => s + v * v, 0)) })
  }
  return out
}

/**
 * Norm of ∂L/∂hₜ at each RNN time step (t = 1..T). BPTT multiplies this by Wₕₕᵀ
 * at every step going back, so it grows toward t=1 when exploding and shrinks
 * when vanishing — the through-time analogue of layerSignalNorms.
 */
export function timeSignalNorms(
  ir: GraphIR,
  grads: Map<string, Tensor>,
): { t: number; norm: number }[] {
  const T = ir.seqLen ?? 0
  const out: { t: number; norm: number }[] = []
  for (let t = 1; t <= T; t++) {
    const g = grads.get(`h@${t}`)
    if (!g) continue
    out.push({ t, norm: Math.sqrt(g.data.reduce((s, v) => s + v * v, 0)) })
  }
  return out
}

/** Mean loss over a dataset (forward only). */
export function datasetLoss(ir: GraphIR, net: Network, samples: Sample[]): number {
  if (samples.length === 0) return 0
  let total = 0
  for (const s of samples) total += runForward(ir, net, s).loss
  return total / samples.length
}

/**
 * True when training has actually broken: the loss is non-finite, or a
 * *parameter* value has exploded past the float range. We deliberately look at
 * the parameters (the things SGD updates) and the loss — NOT at ∂L/∂x or the
 * intermediate activation gradients. ∂L/∂x = Wᵀδ is the most-amplified quantity
 * in a large-weight net and is never applied, so letting it trip the guard
 * produced a misleading "exploded at the input" even when the weights were fine.
 */
export function paramsDiverged(params: Map<string, Tensor>, loss: number): boolean {
  if (!Number.isFinite(loss) || Math.abs(loss) > 1e6) return true
  for (const p of params.values()) {
    const m = maxAbs(p)
    if (!Number.isFinite(m) || m > 1e6) return true
  }
  return false
}
