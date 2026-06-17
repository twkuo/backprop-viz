import { describe, expect, it } from 'vitest'
import { buildRnnIR, type RnnConfig } from './buildRnnIR'
import { aggregateParamGrads, initNetwork } from './network'
import { computeTrace } from './trace'
import { numericalGradient, relError } from './gradcheck'
import { get } from './tensor'
import { mulberry32 } from './rng'
import type { Sample } from './forward'

function makeSample(cfg: RnnConfig, seed: number): Sample {
  const rand = mulberry32(seed * 6151 + 7)
  const x = Array.from({ length: cfg.seqLen * cfg.inputSize }, () => rand() * 2 - 1)
  const y = cfg.outputActivation === 'sigmoid' ? [rand() > 0.5 ? 1 : 0] : [rand() * 2 - 1]
  return { x, y }
}

interface Case {
  outputActivation: 'linear' | 'sigmoid'
  loss: 'mse' | 'bce'
}
const CASES: Case[] = [
  { outputActivation: 'linear', loss: 'mse' },
  { outputActivation: 'sigmoid', loss: 'bce' },
]

describe('RNN gradient check (BPTT, shared weights)', () => {
  for (const cse of CASES) {
    for (const H of [1, 2]) {
      for (const T of [2, 3, 5]) {
        for (const recurrentScale of [0.5, 1, 1.6]) {
          const seed = H * 100 + T * 10 + Math.round(recurrentScale * 10)
          it(`${cse.loss} H=${H} T=${T} scale=${recurrentScale}`, () => {
            const cfg: RnnConfig = {
              inputSize: 1,
              hidden: H,
              outputSize: 1,
              seqLen: T,
              activation: 'tanh',
              outputActivation: cse.outputActivation,
              loss: cse.loss,
              seed,
              recurrentScale,
            }
            const ir = buildRnnIR(cfg)
            const net = initNetwork(ir)
            const sample = makeSample(cfg, seed)
            const trace = computeTrace(ir, net, sample)
            const agg = aggregateParamGrads(ir, trace.grads)

            // every trainable param: analytic (aggregated) vs finite difference
            for (const [name, g] of agg) {
              const [rows, cols] = g.shape
              for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                  const analytic = get(g, r, c)
                  const numeric = numericalGradient(ir, net, sample, name, r, c)
                  expect(
                    relError(analytic, numeric),
                    `${name}[${r},${c}] analytic=${analytic} numeric=${numeric}`,
                  ).toBeLessThan(1e-5)
                }
              }
            }

            // input-step gradients ∂L/∂xₜ
            for (let t = 1; t <= T; t++) {
              const g = trace.grads.get(`x@${t}`)!
              for (let r = 0; r < cfg.inputSize; r++) {
                const numeric = numericalGradient(ir, net, sample, `x@${t}`, r, 0)
                expect(relError(get(g, r, 0), numeric), `x@${t}[${r}]`).toBeLessThan(1e-5)
              }
            }
          })
        }
      }
    }
  }
})

describe('shared-weight gradient = sum of per-step contributions (3-way)', () => {
  it('Σ_t ∂L/∂Whh@t == aggregate(W_hh) == finite difference', () => {
    const cfg: RnnConfig = {
      inputSize: 1,
      hidden: 2,
      outputSize: 1,
      seqLen: 5,
      activation: 'tanh',
      outputActivation: 'linear',
      loss: 'mse',
      seed: 13,
      recurrentScale: 1.2,
    }
    const ir = buildRnnIR(cfg)
    const net = initNetwork(ir)
    const sample = makeSample(cfg, 13)
    const trace = computeTrace(ir, net, sample)

    // manual sum over the per-step Whh@t edges
    const H = cfg.hidden
    const manual = Array.from({ length: H * H }, () => 0)
    for (let t = 1; t <= cfg.seqLen; t++) {
      const g = trace.grads.get(`Whh@${t}`)!
      for (let i = 0; i < manual.length; i++) manual[i] += g.data[i]
    }
    const agg = aggregateParamGrads(ir, trace.grads).get('W_hh')!
    for (let i = 0; i < manual.length; i++) {
      expect(agg.data[i]).toBeCloseTo(manual[i], 10)
    }
    // and both equal the finite-difference dL/dW_hh
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < H; c++) {
        const numeric = numericalGradient(ir, net, sample, 'W_hh', r, c)
        expect(relError(get(agg, r, c), numeric)).toBeLessThan(1e-5)
      }
    }
  })
})
