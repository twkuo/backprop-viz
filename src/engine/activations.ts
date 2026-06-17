export type ActKind = 'relu' | 'sigmoid' | 'tanh' | 'linear'

export interface ActivationDef {
  kind: ActKind
  /** Shown on the vertex, e.g. 'ReLU'. */
  displayName: string
  /** Symbol used in formulas, e.g. 'σ'. */
  symbol: string
  fn(z: number): number
  /** Derivative w.r.t. the pre-activation z. */
  deriv(z: number): number
  /** Human-readable derivative rule, e.g. σ′(z) = σ(z)·(1−σ(z)). */
  derivFormula: string
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z))
}

export const ACTIVATIONS: Record<ActKind, ActivationDef> = {
  relu: {
    kind: 'relu',
    displayName: 'ReLU',
    symbol: 'ReLU',
    fn: (z) => (z > 0 ? z : 0),
    deriv: (z) => (z > 0 ? 1 : 0),
    derivFormula: "ReLU′(z) = 1 if z > 0, else 0",
  },
  sigmoid: {
    kind: 'sigmoid',
    displayName: 'Sigmoid',
    symbol: 'σ',
    fn: sigmoid,
    deriv: (z) => {
      const s = sigmoid(z)
      return s * (1 - s)
    },
    derivFormula: 'σ′(z) = σ(z)·(1−σ(z))',
  },
  tanh: {
    kind: 'tanh',
    displayName: 'Tanh',
    symbol: 'tanh',
    fn: Math.tanh,
    deriv: (z) => {
      const t = Math.tanh(z)
      return 1 - t * t
    },
    derivFormula: 'tanh′(z) = 1 − tanh²(z)',
  },
  linear: {
    kind: 'linear',
    displayName: 'Linear',
    symbol: 'id',
    fn: (z) => z,
    deriv: () => 1,
    derivFormula: 'id′(z) = 1',
  },
}
