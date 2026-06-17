import type { DatasetKind } from '../engine/datasets'
import type { LossKind } from '../engine/losses'

export type ExampleKey = 'vanishing' | 'exploding' | 'rnn-exploding' | 'rnn-vanishing'

/** Display fields shared by every example (feedforward or RNN). */
export interface ActiveExample {
  key: ExampleKey
  name: string
  /** Short line for the button. */
  summary: string
  /** Longer "what to watch" shown in the gradient panel while the example is active. */
  whatToSee: string
}

/** A one-click feedforward teaching scenario: a full network config plus what to look for. */
export interface ExamplePreset extends ActiveExample {
  datasetKind: DatasetKind
  hidden: number[]
  activation: 'relu' | 'sigmoid' | 'tanh'
  loss: LossKind
  seed: number
  weightScale: number
  lr: number
}

/** A one-click RNN teaching scenario. */
export interface RnnExamplePreset extends ActiveExample {
  hidden: number
  seqLen: number
  recurrentScale: number
  activation: 'tanh' | 'linear' | 'relu'
  outputActivation: 'linear' | 'sigmoid'
  loss: LossKind
  seed: number
  lr: number
}

// Constants tuned against the engine so the effect is unmistakable on the first
// backward pass (see examples.test.ts).
export const EXAMPLES: ExamplePreset[] = [
  {
    key: 'vanishing',
    name: 'Vanishing gradients',
    datasetKind: 'circle',
    hidden: [6, 6, 6, 6, 6],
    activation: 'sigmoid',
    loss: 'bce',
    seed: 7,
    weightScale: 1,
    lr: 0.3,
    summary: 'Deep sigmoid net — gradients fade out toward the input',
    whatToSee:
      'Six sigmoid layers. Every backward step multiplies by σ′ ≤ 0.25, so the gradient shrinks geometrically as it travels back. ‖∂L/∂W‖ drops by orders of magnitude from the output layer to layer 1 — the early layers barely learn. Run Backward and watch the red gradient chips get tiny on the left.',
  },
  {
    key: 'exploding',
    name: 'Exploding gradients',
    datasetKind: 'sine',
    hidden: [6, 6, 6, 6, 6],
    activation: 'relu',
    loss: 'mse',
    seed: 2,
    weightScale: 1,
    lr: 1,
    summary: 'Standard init, learning rate far too high → training blows up',
    whatToSee:
      'Standard He initialization — no oversized weights — so at the start the gradient is stable across layers (the bars are roughly level). The problem is the learning rate: it is 1.0, far too high. Press Train a few times — each step overshoots, the weights grow, the loss leaps (≈8 → 10¹⁰ → ∞) and within a couple of steps everything overflows. In practice this — a learning rate too large for the loss surface — is the usual way gradients explode, not a bad init.',
  },
]

// RNN examples — the canonical home of exploding/vanishing gradients. Same Wₕₕ
// is reused at every step, so BPTT multiplies the signal by it T times.
// Constants tuned in examples.test.ts.
export const EXAMPLES_RNN: RnnExamplePreset[] = [
  {
    key: 'rnn-exploding',
    name: 'RNN: exploding gradients',
    hidden: 1,
    seqLen: 12,
    recurrentScale: 1.5,
    activation: 'linear',
    outputActivation: 'linear',
    loss: 'mse',
    seed: 1,
    lr: 0.01,
    summary: 'Recurrent weight > 1 — the gradient compounds through time',
    whatToSee:
      'A scalar RNN with a linear recurrence (no tanh squashing) over 12 steps, Wₕₕ = 1.5. Backward, BPTT multiplies ∂L/∂h by Wₕₕ at every step, so ‖∂L/∂hₜ‖ grows like 1.5^(T−t) toward t=1 — here ~90× larger at the first step than near the loss. (A real tanh RNN hits this too, but tanh’s bounded output keeps the state from blowing up on a single pass, which hides it — the linear recurrence makes the pure Wₕₕ effect plain.) Run Backward and watch the bars climb steeply to the left.',
  },
  {
    key: 'rnn-vanishing',
    name: 'RNN: vanishing gradients',
    hidden: 1,
    seqLen: 12,
    recurrentScale: 0.5,
    activation: 'tanh',
    outputActivation: 'linear',
    loss: 'mse',
    seed: 2,
    lr: 0.05,
    summary: 'Recurrent weight < 1 — early steps stop learning',
    whatToSee:
      'A vanilla tanh RNN over 12 steps with Wₕₕ = 0.5. Each backward step multiplies by Wₕₕ·tanh′ < 1, so ‖∂L/∂hₜ‖ decays to almost nothing at t=1 — the earliest inputs barely affect the loss gradient. This is why a plain RNN forgets long-range dependencies.',
  },
]
