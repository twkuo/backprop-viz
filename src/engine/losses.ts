export type LossKind = 'mse' | 'bce'

/** Clamp for BCE numerical stability; never affects what the user configures. */
export const BCE_EPS = 1e-7

export interface LossDef {
  kind: LossKind
  displayName: string
  /** Per-component loss; total loss is the sum over output components (output size is 1 here). */
  fn(yhat: number, y: number): number
  /** ∂L/∂ŷ for one component. */
  dYhat(yhat: number, y: number): number
  formula: string
  gradFormula: string
}

function clampP(p: number): number {
  return Math.min(1 - BCE_EPS, Math.max(BCE_EPS, p))
}

export const LOSSES: Record<LossKind, LossDef> = {
  mse: {
    kind: 'mse',
    displayName: 'MSE',
    fn: (yhat, y) => (yhat - y) ** 2,
    dYhat: (yhat, y) => 2 * (yhat - y),
    formula: 'L = (ŷ − y)²',
    gradFormula: '∂L/∂ŷ = 2(ŷ − y)',
  },
  bce: {
    kind: 'bce',
    displayName: 'Binary Cross-Entropy',
    fn: (yhat, y) => {
      const p = clampP(yhat)
      return -(y * Math.log(p) + (1 - y) * Math.log(1 - p))
    },
    dYhat: (yhat, y) => {
      const p = clampP(yhat)
      return (p - y) / (p * (1 - p))
    },
    formula: 'L = −[y·ln ŷ + (1−y)·ln(1−ŷ)]',
    gradFormula: '∂L/∂ŷ = (ŷ − y) / (ŷ·(1−ŷ))',
  },
}
