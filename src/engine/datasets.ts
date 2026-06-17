import type { Sample } from './forward'
import type { LossKind } from './losses'
import { mulberry32 } from './rng'

export type DatasetKind = 'sine' | 'xor' | 'circle'

export interface DatasetDef {
  kind: DatasetKind
  displayName: string
  task: 'regression' | 'classification'
  inputSize: number
  /** Loss the dataset defaults to; classification may switch to MSE for comparison. */
  defaultLoss: LossKind
  outputActivation: 'linear' | 'sigmoid'
  /** Learning rate that reliably converges with the suggested architecture. */
  suggestedLr: number
  description: string
  generate(seed: number): Sample[]
}

export const DATASETS: Record<DatasetKind, DatasetDef> = {
  sine: {
    kind: 'sine',
    displayName: 'Sine (regression)',
    task: 'regression',
    inputSize: 1,
    defaultLoss: 'mse',
    outputActivation: 'linear',
    suggestedLr: 0.05,
    description: 'Fit y = sin(πx) on 48 evenly spaced points, x ∈ [−1, 1].',
    generate: () => {
      const n = 48
      const samples: Sample[] = []
      for (let i = 0; i < n; i++) {
        const x = -1 + (2 * i) / (n - 1)
        samples.push({ x: [x], y: [Math.sin(Math.PI * x)] })
      }
      return samples
    },
  },
  xor: {
    kind: 'xor',
    displayName: 'XOR (classification)',
    task: 'classification',
    inputSize: 2,
    defaultLoss: 'bce',
    outputActivation: 'sigmoid',
    suggestedLr: 0.5,
    description: 'The four corners (±1, ±1); label 1 when signs differ.',
    generate: () => [
      { x: [-1, -1], y: [0] },
      { x: [1, 1], y: [0] },
      { x: [-1, 1], y: [1] },
      { x: [1, -1], y: [1] },
    ],
  },
  circle: {
    kind: 'circle',
    displayName: 'Circle (classification)',
    task: 'classification',
    inputSize: 2,
    defaultLoss: 'bce',
    outputActivation: 'sigmoid',
    suggestedLr: 0.1,
    description: '64 random points in [−1, 1]²; label 1 inside radius 0.7.',
    generate: (seed) => {
      const rand = mulberry32(seed ^ 0x9e3779b9)
      const samples: Sample[] = []
      for (let i = 0; i < 64; i++) {
        const x1 = rand() * 2 - 1
        const x2 = rand() * 2 - 1
        samples.push({ x: [x1, x2], y: [x1 * x1 + x2 * x2 < 0.49 ? 1 : 0] })
      }
      return samples
    },
  },
}
