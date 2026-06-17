# Backpropagation Visualizer

An interactive web app that shows **how backpropagation works**, drawn the way
courses like CS231n teach it — as a **computational graph** where:

- **Edges are variables and parameters** (inputs `x`, weights `w`, biases `b`,
  pre-activations `z`, activations `a`, the loss `L`). Every edge carries its
  forward **value** (blue) and, once the backward pass reaches it, its
  **gradient ∂L/∂·** (red).
- **Vertices are functions** (`MatMul`, `+ b`, activations, the loss, and the
  per-neuron `Σ` / `σ` in the neuron view).

A gradient pulse travels backwards along the edges, vertex by vertex, while a
side panel shows the exact chain-rule arithmetic of the current step with the
real numbers substituted.

## Run it

```bash
npm install
npm run dev        # http://localhost:5173
npm run test       # engine + timeline + convergence test suite
npm run build      # type-check + production build (dist/)
npm run preview    # serve the production build
```

## What you can do

- **Two model families** — a top toggle switches between a **feed-forward**
  network and an **RNN (BPTT)**. The RNN is the same engine: it's just unrolled
  over time into the same computational graph (one column per time step), with
  the recurrent weights W_xh / W_hh / b_h **shared** across every step. Back-prop
  through it is Backprop-Through-Time, and because the gradient is multiplied by
  W_hh at every step it's the canonical home of exploding / vanishing gradients.
  - **RNN: exploding gradients** — a linear recurrence with W_hh = 1.5 over 12
    steps: ‖∂L/∂hₜ‖ grows ~1.5^(T−t), ~90× larger at t=1 than at the loss.
  - **RNN: vanishing gradients** — a vanilla tanh RNN with W_hh = 0.5: the signal
    decays to almost nothing at the earliest steps, so long-range memory is lost.
  - The **Gradient-through-time** panel plots ‖∂L/∂hₜ‖ per step (log scale); the
    backward animation narrates "this is the BPTT multiply by W_hhᵀ again" each
    step. (tanh's bounded output damps *exploding* on a single pass, so the
    exploding example uses a linear recurrence to show the pure W_hh effect; you
    can switch the recurrent activation to tanh/linear/ReLU yourself.)
- **One-click examples** — two preset deep networks that make classic training
  problems visible:
  - **Vanishing gradients** — six sigmoid layers; each backward step multiplies
    by σ′ ≤ 0.25 so the signal fades to ~10⁻⁴ at the input.
  - **Exploding gradients** — a deep ReLU net with **standard** He init (no
    oversized weights): at init the gradients are stable across layers. The
    catch is a learning rate of 1.0 — far too high. Train a couple of steps and
    each update overshoots: the weights grow, the loss leaps (≈8 → 10¹⁰ → ∞),
    and it overflows. This is the usual real cause of exploding gradients — the
    learning rate, not the initialization.
- **Configure the network** — number of hidden layers (≤ 6) and neurons per
  layer (≤ 16), hidden activation (Tanh / Sigmoid / ReLU), loss (MSE or
  Binary Cross-Entropy for classification; regression is locked to MSE), the
  init seed, and an **init weight-scale** knob (1× = standard He/Xavier; crank
  it up toward exploding, down toward vanishing).
- **Pick a dataset** (auto-generated, seeded):
  - `Sine` — 1-D regression on y = sin(πx) → linear output + MSE
  - `XOR` — the four ±1 corners → sigmoid output + BCE
  - `Circle` — 2-D points labeled by radius → sigmoid output + BCE
- **Two graph granularities** (toggle top-right, or click any op vertex):
  - **Layer ops** — the tensor-level graph (`MatMul → +b → σ → … → Loss`),
    with vector/matrix edges shown as mini heatmaps (blue = positive,
    orange = negative).
  - **Neurons** — every weight `w_ji`, bias `b_j`, and activation `a_i` is its
    own scalar edge. Available for networks up to 3 hidden layers × 5 neurons.
- **Topology first, then run it** — a freshly built network shows only its
  structure: no values, no gradients. Press **Forward** to compute and reveal
  the values, then **Backward** to reveal the gradients (or **Full pass** for
  both). This keeps the forward→backward causality explicit — gradients are
  something you *compute by running a pass*, not something that exists before
  you do anything.
- **Animate** — `Forward`, `Backward`, or `Full pass`; play / pause / single
  step / scrub back / skip to end; speed 0.25×–4×. Keyboard: `space` = play,
  `→` = step, `←` = back.
- **Train for real** — the animated pass *is* one SGD step on the current
  sample: when it finishes, `W ← W − η·∂L/∂W` is applied and the parameter
  chips flash. `Train ×200 fast` runs without animation while the loss curve
  and heatmaps update live. Exploding gradients trigger a warning banner.
- **See the whole batch** — the Loss panel draws one bar per sample at the
  current weights with the batch mean `L̄ = (1/N)·ΣLᵢ` as a dashed line;
  click a bar to load that sample into the graph. The control bar shows the
  current sample's `L` next to the batch `L̄`, and the history curve tracks
  `L̄` after every SGD step.
- **Watch the gradient signal by layer** — the right panel plots
  `‖δˡ‖ = ‖∂L/∂zˡ‖` per layer on a log scale: the back-propagated signal the
  chain rule multiplies layer to layer. A staircase falling toward the input
  means vanishing, rising means exploding; a one-line verdict calls it out.
- **Inspect** — hover/click any edge or vertex. For a variable the Inspector
  shows its value & gradient (matrices as tables) plus its **provenance**:
  which function produced it (with the formula and current numbers
  substituted) and where it flows next. For a function vertex it lists the
  inputs, the output, the substituted formula, and the local backward rule.
  Hovering a weight co-highlights the activation it multiplies.

## Things worth watching

- **Gradients add at forks.** In the neuron view a value that feeds several
  neurons passes through a small junction dot. During the backward pass each
  consumer Σ contributes `w·δ` along its branch, and the chip on the source
  edge accumulates `0.31 + …` until the last contribution makes it final —
  the multivariable chain rule made visible.
- **The BCE × sigmoid cancellation.** With a sigmoid output and cross-entropy
  loss, the ugly `(ŷ−y)/(ŷ(1−ŷ))` gradient meets the sigmoid derivative
  `ŷ(1−ŷ)` and collapses to `ŷ − y`. The panel points it out on that step.
- **Dead ReLUs.** When a pre-activation is negative, ReLU′ = 0 and the step
  note shows the gradient being gated to zero.
- **`+ b` is a gradient distributor** — it passes the upstream gradient
  through unchanged; `MatMul` routes gradients with the transposed weights.

## Math conventions

- Column vectors; layer `l` computes `z′ˡ = Wˡ·aˡ⁻¹`, `zˡ = z′ˡ + bˡ`,
  `aˡ = σ(zˡ)`, with `Wˡ ∈ ℝ^(n_l × n_{l−1})` and `w_ji` = weight from source
  neuron `i` to target neuron `j`.
- Losses (single output): `MSE = (ŷ − y)²` with `∂L/∂ŷ = 2(ŷ − y)`;
  `BCE = −[y·ln ŷ + (1−y)·ln(1−ŷ)]` with `∂L/∂ŷ = (ŷ−y)/(ŷ(1−ŷ))`, `ŷ`
  clamped to `[1e−7, 1−1e−7]` for stability.
- Init: He for ReLU, Xavier otherwise; biases get a small random value (exact
  zeros leave the symmetric XOR corners on an attracting saddle at `W = 0`).
- Training is single-sample SGD with a per-epoch shuffled order; the loss
  curve plots the full-dataset mean loss after each step.
- Identity output activations are omitted from the graph (regression goes
  `+ b → Loss` directly). Softmax / multi-class is out of scope.

## Architecture (src/)

| Folder | Contents |
| --- | --- |
| `engine/` | Pure-TS math: tensor ops, graph IR (`buildGraphIR`), forward/backward traversals that record every value, gradient and backward event, datasets, SGD, numerical gradient checking. Zero React imports; fully unit-tested. |
| `graph/` | View-models: the IR rendered 1:1 (`buildLayerVis`) or expanded per neuron (`buildNeuronVis`), plus the animation `timeline` (steps → pulses + reveals + explanations). |
| `layout/` | Deterministic layered layout helpers (bezier/ports/anchors). |
| `anim/` | `AnimationDriver`: a rAF loop that moves pooled SVG pulse circles along edge paths via `getPointAtLength`, bypassing React; React commits only at step boundaries. |
| `state/` | zustand store (config / trace / playback / training) and pure display-policy selectors — chip visibility derives from `completedSteps`, so scrubbing is always consistent. |
| `components/` | React + SVG rendering: canvas, chips, heatmaps, panels, controls. |

The tensor-level IR is the single source of truth: the neuron view and its
per-scalar animation steps are pure indexed reads of the same trace, so both
views are consistent by construction (enforced by `timeline.test.ts`).
