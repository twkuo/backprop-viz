import { describe, expect, it } from 'vitest'
import { buildGraphIR, type NetworkConfig } from '../engine/graphIR'
import { buildRnnIR, generateRnnDataset, type RnnConfig } from '../engine/buildRnnIR'
import { initNetwork, sgdStep } from '../engine/network'
import { computeTrace, datasetLoss, layerSignalNorms, paramsDiverged, timeSignalNorms } from '../engine/trace'
import { DATASETS } from '../engine/datasets'
import { EXAMPLES, EXAMPLES_RNN, type ExamplePreset, type RnnExamplePreset } from './examples'

function configOf(ex: ExamplePreset): NetworkConfig {
  const ds = DATASETS[ex.datasetKind]
  return {
    inputSize: ds.inputSize,
    hidden: ex.hidden,
    outputSize: 1,
    activation: ex.activation,
    outputActivation: ds.outputActivation,
    loss: ex.loss,
    seed: ex.seed,
    weightScale: ex.weightScale,
  }
}

function signalNorms(ex: ExamplePreset) {
  const ir = buildGraphIR(configOf(ex))
  const net = initNetwork(ir)
  const dataset = DATASETS[ex.datasetKind].generate(ex.seed)
  const trace = computeTrace(ir, net, dataset[0])
  return {
    norms: layerSignalNorms(ir, trace.grads).map((n) => n.norm),
    diverged: !Number.isFinite(trace.loss),
  }
}

/** Replicate the store's "Train 1 step" path: sequential samples, return the step it diverges on (or -1). */
function stepsToDivergence(ex: ExamplePreset, maxSteps: number): number {
  const ir = buildGraphIR(configOf(ex))
  let net = initNetwork(ir)
  const data = DATASETS[ex.datasetKind].generate(ex.seed)
  let si = 0
  for (let k = 1; k <= maxSteps; k++) {
    net = sgdStep(ir, net, computeTrace(ir, net, data[si]).grads, ex.lr)
    si = (si + 1) % data.length
    if (paramsDiverged(net.params, datasetLoss(ir, net, data))) return k
  }
  return -1
}

const get = (key: string) => EXAMPLES.find((e) => e.key === key)!

describe('gradient examples (δ = ∂L/∂z signal)', () => {
  it('vanishing: the back-prop signal shrinks sharply toward the input layer', () => {
    const { norms } = signalNorms(get('vanishing'))
    const first = norms[0] // layer 1 (input side)
    const last = norms[norms.length - 1] // output side
    expect(norms.every(Number.isFinite)).toBe(true)
    expect(first).toBeGreaterThan(0)
    // δ at the input is far smaller than at the output → vanishing
    expect(last / first).toBeGreaterThan(20)
  })

  it('exploding: with standard init the signal starts roughly stable across layers (no spatial blow-up at init)', () => {
    const { norms, diverged } = signalNorms(get('exploding'))
    expect(diverged).toBe(false)
    expect(norms.every(Number.isFinite)).toBe(true)
    // He init keeps ‖δ‖ ~O(1) across layers — neither vanishing nor exploding at init
    const ratio = norms[0] / norms[norms.length - 1]
    expect(ratio).toBeGreaterThan(0.1)
    expect(ratio).toBeLessThan(10)
  })

  it('exploding: the too-high learning rate makes training overflow within a few steps (real divergence)', () => {
    const step = stepsToDivergence(get('exploding'), 8)
    expect(step).toBeGreaterThan(0)
    expect(step).toBeLessThanOrEqual(4)
  })

  it('vanishing: training stays stable (does not diverge)', () => {
    expect(stepsToDivergence(get('vanishing'), 30)).toBe(-1)
  })
})

function rnnTimeRatio(preset: RnnExamplePreset) {
  const cfg: RnnConfig = {
    inputSize: 1,
    hidden: preset.hidden,
    outputSize: 1,
    seqLen: preset.seqLen,
    activation: preset.activation,
    outputActivation: preset.outputActivation,
    loss: preset.loss,
    seed: preset.seed,
    recurrentScale: preset.recurrentScale,
  }
  const ir = buildRnnIR(cfg)
  const net = initNetwork(ir)
  const trace = computeTrace(ir, net, generateRnnDataset(cfg)[0])
  const norms = timeSignalNorms(ir, trace.grads).map((n) => n.norm)
  return { norms, ratio: norms[0] / norms[norms.length - 1] } // ‖∂L/∂h₁‖ / ‖∂L/∂h_T‖
}

const getRnn = (key: string) => EXAMPLES_RNN.find((e) => e.key === key)!

describe('RNN examples (gradient through time)', () => {
  it('exploding: ‖∂L/∂hₜ‖ grows steeply toward t=1 (and stays finite for one pass)', () => {
    const { norms, ratio } = rnnTimeRatio(getRnn('rnn-exploding'))
    expect(norms.every(Number.isFinite)).toBe(true)
    expect(ratio).toBeGreaterThan(20) // far bigger at the earliest step than near the loss
  })

  it('vanishing: ‖∂L/∂hₜ‖ decays to almost nothing toward t=1', () => {
    const { norms, ratio } = rnnTimeRatio(getRnn('rnn-vanishing'))
    expect(norms.every(Number.isFinite)).toBe(true)
    expect(ratio).toBeLessThan(0.05)
  })
})
