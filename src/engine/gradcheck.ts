import type { GraphIR } from './graphIR'
import type { Network } from './network'
import type { Sample } from './forward'
import { runForward } from './forward'
import { get, set, clone } from './tensor'

/**
 * Centered finite-difference estimate of ∂L/∂(edge[r,c]).
 * Works for trainable params (by name — perturbing a shared RNN weight affects
 * all its edges, so this yields the aggregated dL/dθ), the FF input 'X', and an
 * RNN input step 'x@t'.
 */
export function numericalGradient(
  ir: GraphIR,
  net: Network,
  sample: Sample,
  edgeId: string,
  r: number,
  c: number,
  eps = 1e-4,
): number {
  const lossAt = (delta: number): number => {
    if (edgeId === 'X') {
      const x = sample.x.slice()
      x[r] += delta
      return runForward(ir, net, { x, y: sample.y }).loss
    }
    if (edgeId.startsWith('x@')) {
      const t = Number(edgeId.slice(2)) // 1-based step
      const x = sample.x.slice()
      x[(t - 1) * ir.config.inputSize + r] += delta
      return runForward(ir, net, { x, y: sample.y }).loss
    }
    const params = new Map(net.params)
    const p = clone(net.params.get(edgeId)!)
    set(p, r, c, get(p, r, c) + delta)
    params.set(edgeId, p)
    return runForward(ir, { params }, sample).loss
  }
  return (lossAt(eps) - lossAt(-eps)) / (2 * eps)
}

/** Relative error between analytic and numerical gradients. */
export function relError(analytic: number, numerical: number): number {
  const denom = Math.max(1e-8, Math.abs(analytic) + Math.abs(numerical))
  return Math.abs(analytic - numerical) / denom
}
