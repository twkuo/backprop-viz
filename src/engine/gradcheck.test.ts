import { describe, expect, it } from 'vitest'
import { buildGraphIR, type NetworkConfig } from './graphIR'
import { initNetwork } from './network'
import { computeTrace } from './trace'
import { numericalGradient, relError } from './gradcheck'
import { mulberry32 } from './rng'
import { get } from './tensor'
import type { Sample } from './forward'

interface Case {
  activation: 'tanh' | 'sigmoid'
  outputActivation: 'linear' | 'sigmoid'
  loss: 'mse' | 'bce'
}

const CASES: Case[] = [
  { activation: 'tanh', outputActivation: 'linear', loss: 'mse' },
  { activation: 'sigmoid', outputActivation: 'linear', loss: 'mse' },
  { activation: 'tanh', outputActivation: 'sigmoid', loss: 'bce' },
  { activation: 'sigmoid', outputActivation: 'sigmoid', loss: 'bce' },
]
const SHAPES: number[][] = [[3], [4, 3], [2, 2, 2]]
const SEEDS = [1, 2, 3]

function makeSample(seed: number, loss: 'mse' | 'bce'): Sample {
  const rand = mulberry32(seed * 7919 + 13)
  const x = [rand() * 2 - 1, rand() * 2 - 1]
  const y = loss === 'bce' ? [rand() > 0.5 ? 1 : 0] : [rand() * 2 - 1]
  return { x, y }
}

function checkAllGradients(config: NetworkConfig, sample: Sample, tol: number): void {
  const ir = buildGraphIR(config)
  const net = initNetwork(ir)
  const trace = computeTrace(ir, net, sample)
  const edgeIds = [...net.params.keys(), 'X']
  for (const edgeId of edgeIds) {
    const g = trace.grads.get(edgeId)!
    const [rows, cols] = g.shape
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const analytic = get(g, r, c)
        const numerical = numericalGradient(ir, net, sample, edgeId, r, c)
        const err = relError(analytic, numerical)
        expect(
          err,
          `${edgeId}[${r},${c}] analytic=${analytic} numerical=${numerical}`,
        ).toBeLessThan(tol)
      }
    }
  }
}

describe('numerical gradient check (smooth activations)', () => {
  for (const cse of CASES) {
    for (const hidden of SHAPES) {
      for (const seed of SEEDS) {
        it(`${cse.activation}/${cse.loss} hidden=[${hidden}] seed=${seed}`, () => {
          const config: NetworkConfig = {
            inputSize: 2,
            hidden,
            outputSize: 1,
            activation: cse.activation,
            outputActivation: cse.outputActivation,
            loss: cse.loss,
            seed,
          }
          checkAllGradients(config, makeSample(seed, cse.loss), 1e-5)
        })
      }
    }
  }
})

describe('numerical gradient check (ReLU, away from the kink)', () => {
  it('relu/mse hidden=[4,3]', () => {
    // Find a seed whose pre-activations are all well away from z = 0, where
    // the centered difference would straddle the kink.
    for (let seed = 1; seed < 60; seed++) {
      const config: NetworkConfig = {
        inputSize: 2,
        hidden: [4, 3],
        outputSize: 1,
        activation: 'relu',
        outputActivation: 'linear',
        loss: 'mse',
        seed,
      }
      const ir = buildGraphIR(config)
      const net = initNetwork(ir)
      const sample = makeSample(seed, 'mse')
      const trace = computeTrace(ir, net, sample)
      const nearKink = ['Z1', 'Z2'].some((id) =>
        trace.values.get(id)!.data.some((z) => Math.abs(z) < 1e-3),
      )
      if (nearKink) continue
      checkAllGradients(config, sample, 1e-4)
      return
    }
    throw new Error('no kink-safe seed found in 60 tries')
  })
})
