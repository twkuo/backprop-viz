import type { GraphIR } from './graphIR'
import type { Network } from './network'
import type { Sample } from './forward'
import { sgdStep } from './network'
import { computeTrace, datasetLoss, paramsDiverged } from './trace'
import { mulberry32 } from './rng'

export interface TrainResult {
  net: Network
  /** Mean dataset loss after each applied step. */
  lossPoints: number[]
  diverged: boolean
}

/** Fisher–Yates shuffle of 0..n-1 with a seeded PRNG. */
export function shuffledIndices(n: number, seed: number): number[] {
  const rand = mulberry32((seed * 2654435761) >>> 0)
  const idx = Array.from({ length: n }, (_, i) => i)
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1))
    ;[idx[i], idx[j]] = [idx[j], idx[i]]
  }
  return idx
}

/**
 * Run `steps` single-sample SGD steps, visiting the dataset in a per-epoch
 * shuffled order. `startStep` is the global step counter so successive calls
 * continue the same epoch schedule deterministically.
 */
export function trainSteps(
  ir: GraphIR,
  net: Network,
  dataset: Sample[],
  lr: number,
  steps: number,
  startStep: number,
): TrainResult {
  const lossPoints: number[] = []
  let current = net
  const n = dataset.length
  let epoch = -1
  let order: number[] = []
  for (let k = 0; k < steps; k++) {
    const g = startStep + k
    const e = Math.floor(g / n)
    if (e !== epoch) {
      epoch = e
      order = shuffledIndices(n, e + 1)
    }
    const trace = computeTrace(ir, current, dataset[order[g % n]])
    current = sgdStep(ir, current, trace.grads, lr)
    const loss = datasetLoss(ir, current, dataset)
    lossPoints.push(loss)
    if (paramsDiverged(current.params, loss)) {
      return { net: current, lossPoints, diverged: true }
    }
  }
  return { net: current, lossPoints, diverged: false }
}
