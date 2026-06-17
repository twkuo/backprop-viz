import { describe, expect, it } from 'vitest'
import { buildGraphIR, type NetworkConfig } from './graphIR'
import { initNetwork } from './network'
import { DATASETS } from './datasets'
import { trainSteps } from './train'

interface Scenario {
  name: string
  dataset: 'sine' | 'xor' | 'circle'
  hidden: number[]
  activation: 'relu' | 'sigmoid' | 'tanh'
  lr: number
  steps: number
  targetLoss: number
  seeds: number[]
}

// Documented "this definitely learns" presets — guards the whole training path
// (init, forward, backward, SGD, shuffling) against regressions.
const SCENARIOS: Scenario[] = [
  {
    name: 'xor + tanh [4]',
    dataset: 'xor',
    hidden: [4],
    activation: 'tanh',
    lr: 0.5,
    steps: 3000,
    targetLoss: 0.05,
    seeds: [42, 1, 2],
  },
  {
    name: 'sine + tanh [8]',
    dataset: 'sine',
    hidden: [8],
    activation: 'tanh',
    lr: 0.05,
    steps: 4000,
    targetLoss: 0.05,
    seeds: [42, 1, 2],
  },
  {
    name: 'circle + relu [6,6]',
    dataset: 'circle',
    hidden: [6, 6],
    activation: 'relu',
    lr: 0.1,
    steps: 4000,
    targetLoss: 0.25,
    seeds: [42, 1, 2],
  },
]

describe('training convergence', () => {
  for (const sc of SCENARIOS) {
    for (const seed of sc.seeds) {
      it(`${sc.name} seed=${seed} reaches loss < ${sc.targetLoss}`, () => {
        const ds = DATASETS[sc.dataset]
        const config: NetworkConfig = {
          inputSize: ds.inputSize,
          hidden: sc.hidden,
          outputSize: 1,
          activation: sc.activation,
          outputActivation: ds.outputActivation,
          loss: ds.defaultLoss,
          seed,
        }
        const ir = buildGraphIR(config)
        const dataset = ds.generate(seed)
        const result = trainSteps(ir, initNetwork(ir), dataset, sc.lr, sc.steps, 0)
        expect(result.diverged).toBe(false)
        const finalLoss = result.lossPoints[result.lossPoints.length - 1]
        expect(finalLoss, `final loss ${finalLoss}`).toBeLessThan(sc.targetLoss)
      })
    }
  }
})
