import type { LossKind } from './losses'
import type { GraphIR, NetworkConfig, OpNode, ParamSpec, VarEdge } from './graphIR'
import type { Sample } from './forward'
import { toSub } from './format'
import { mulberry32 } from './rng'

/**
 * Vanilla RNN, unrolled over T time steps into the same tensor IR.
 *   hₜ = tanh(W_xh·xₜ + W_hh·hₜ₋₁ + b_h),  h₀ = 0
 *   ŷ  = [σ](W_hy·h_T + b_y)   (single output at the last step)
 * W_xh, W_hh, b_h are SHARED across every step: each step has its own param edge
 * (Wxh@t, Whh@t, bh@t) all mapping to one trainable parameter (W_xh, W_hh, b_h),
 * so their per-step gradients sum — that sum is BPTT.
 */
export interface RnnConfig {
  inputSize: number // I
  hidden: number // H
  outputSize: number // O (1)
  seqLen: number // T
  /** Recurrent nonlinearity: 'tanh' = vanilla; 'linear' isolates the pure W_hh effect. */
  activation: 'tanh' | 'linear' | 'relu'
  outputActivation: 'linear' | 'sigmoid'
  loss: LossKind
  seed: number
  /** Recurrent-weight std knob: <1 → vanishing, >1 → exploding through time. */
  recurrentScale: number
  weightScale?: number
}

export function buildRnnIR(cfg: RnnConfig): GraphIR {
  const nodes = new Map<string, OpNode>()
  const edges = new Map<string, VarEdge>()
  const topoOrder: string[] = []
  const params: ParamSpec[] = []
  const { inputSize: I, hidden: H, outputSize: O, seqLen: T } = cfg

  const addNode = (n: OpNode) => nodes.set(n.id, n)
  const addEdge = (e: VarEdge) => edges.set(e.id, e)

  // h₀ = 0 (explicit zero source → uniform topology, complete BPTT chain)
  addNode({ id: 'src:h0', kind: 'source', layer: 0, inputs: [], outputs: ['h@0'] })
  addEdge({ id: 'h@0', name: 'h₀', role: 'data', from: 'src:h0', to: 'mhh@1', shape: [H, 1], layer: 0 })

  // shared-parameter specs (RNG draw order: W_xh, W_hh, b_h, W_hy, b_y)
  params.push({ name: 'W_xh', shape: [H, I], init: 'xavier', fanIn: I, fanOut: H })
  // deterministic recurrent weight = recurrentScale · I → exact spectral radius
  params.push({ name: 'W_hh', shape: [H, H], init: 'identity', fanIn: H, fanOut: H, std: cfg.recurrentScale })
  params.push({ name: 'b_h', shape: [H, 1], init: 'bias', fanIn: H, fanOut: 1 })

  for (let t = 1; t <= T; t++) {
    const prevH = t === 1 ? 'h@0' : `h@${t - 1}`
    // per-step input + shared param edges
    addNode({ id: `src:x@${t}`, kind: 'source', layer: t, inputs: [], outputs: [`x@${t}`] })
    addEdge({ id: `x@${t}`, name: `x${toSub(t)}`, role: 'data', from: `src:x@${t}`, to: `mxh@${t}`, shape: [I, 1], layer: t })
    addNode({ id: `src:Wxh@${t}`, kind: 'source', layer: t, inputs: [], outputs: [`Wxh@${t}`] })
    addEdge({ id: `Wxh@${t}`, name: 'Wxh', role: 'param', from: `src:Wxh@${t}`, to: `mxh@${t}`, shape: [H, I], layer: t, param: 'W_xh' })
    addNode({ id: `src:Whh@${t}`, kind: 'source', layer: t, inputs: [], outputs: [`Whh@${t}`] })
    addEdge({ id: `Whh@${t}`, name: 'Whh', role: 'param', from: `src:Whh@${t}`, to: `mhh@${t}`, shape: [H, H], layer: t, param: 'W_hh' })
    addNode({ id: `src:bh@${t}`, kind: 'source', layer: t, inputs: [], outputs: [`bh@${t}`] })
    addEdge({ id: `bh@${t}`, name: 'bh', role: 'param', from: `src:bh@${t}`, to: `bias@${t}`, shape: [H, 1], layer: t, param: 'b_h' })

    // mxh = W_xh·xₜ
    addNode({ id: `mxh@${t}`, kind: 'matmul', layer: t, inputs: [`x@${t}`, `Wxh@${t}`], outputs: [`oxh@${t}`] })
    topoOrder.push(`mxh@${t}`)
    addEdge({ id: `oxh@${t}`, name: 'Wxh·x', role: 'data', from: `mxh@${t}`, to: `add@${t}`, shape: [H, 1], layer: t })
    // mhh = W_hh·hₜ₋₁
    addNode({ id: `mhh@${t}`, kind: 'matmul', layer: t, inputs: [prevH, `Whh@${t}`], outputs: [`ohh@${t}`] })
    topoOrder.push(`mhh@${t}`)
    addEdge({ id: `ohh@${t}`, name: 'Whh·h', role: 'data', from: `mhh@${t}`, to: `add@${t}`, shape: [H, 1], layer: t })
    // s = mxh + mhh
    addNode({ id: `add@${t}`, kind: 'add', layer: t, inputs: [`oxh@${t}`, `ohh@${t}`], outputs: [`s@${t}`] })
    topoOrder.push(`add@${t}`)
    addEdge({ id: `s@${t}`, name: `s${toSub(t)}`, role: 'data', from: `add@${t}`, to: `bias@${t}`, shape: [H, 1], layer: t })
    // z = s + b_h
    addNode({ id: `bias@${t}`, kind: 'addbias', layer: t, inputs: [`s@${t}`, `bh@${t}`], outputs: [`z@${t}`] })
    topoOrder.push(`bias@${t}`)
    addEdge({ id: `z@${t}`, name: `z${toSub(t)}`, role: 'data', from: `bias@${t}`, to: `act@${t}`, shape: [H, 1], layer: t })
    // h = tanh(z)
    const hConsumer = t === T ? 'mhy' : `mhh@${t + 1}`
    addNode({ id: `act@${t}`, kind: 'activation', layer: t, inputs: [`z@${t}`], outputs: [`h@${t}`], meta: { activation: cfg.activation } })
    topoOrder.push(`act@${t}`)
    addEdge({ id: `h@${t}`, name: `h${toSub(t)}`, role: 'data', from: `act@${t}`, to: hConsumer, shape: [H, 1], layer: t })
  }

  // output head at the last step: ŷ = [σ](W_hy·h_T + b_y)
  const hasOutAct = cfg.outputActivation === 'sigmoid'
  params.push({ name: 'W_hy', shape: [O, H], init: 'xavier', fanIn: H, fanOut: O })
  params.push({ name: 'b_y', shape: [O, 1], init: 'bias', fanIn: O, fanOut: 1 })
  addNode({ id: 'src:W_hy', kind: 'source', layer: T + 1, inputs: [], outputs: ['W_hy'] })
  addEdge({ id: 'W_hy', name: 'Why', role: 'param', from: 'src:W_hy', to: 'mhy', shape: [O, H], layer: T + 1 })
  addNode({ id: 'src:b_y', kind: 'source', layer: T + 1, inputs: [], outputs: ['b_y'] })
  addEdge({ id: 'b_y', name: 'by', role: 'param', from: 'src:b_y', to: 'biaso', shape: [O, 1], layer: T + 1 })

  addNode({ id: 'mhy', kind: 'matmul', layer: T + 1, inputs: [`h@${T}`, 'W_hy'], outputs: ['ohy'] })
  topoOrder.push('mhy')
  addEdge({ id: 'ohy', name: 'Why·h', role: 'data', from: 'mhy', to: 'biaso', shape: [O, 1], layer: T + 1 })

  const postBias = hasOutAct ? 'zo' : 'Yhat'
  addNode({ id: 'biaso', kind: 'addbias', layer: T + 1, inputs: ['ohy', 'b_y'], outputs: [postBias] })
  topoOrder.push('biaso')
  if (hasOutAct) {
    addEdge({ id: 'zo', name: 'zo', role: 'data', from: 'biaso', to: 'acto', shape: [O, 1], layer: T + 1 })
    addNode({ id: 'acto', kind: 'activation', layer: T + 1, inputs: ['zo'], outputs: ['Yhat'], meta: { activation: 'sigmoid' } })
    topoOrder.push('acto')
    addEdge({ id: 'Yhat', name: 'ŷ', role: 'data', from: 'acto', to: 'loss', shape: [O, 1], layer: T + 1 })
  } else {
    addEdge({ id: 'Yhat', name: 'ŷ', role: 'data', from: 'biaso', to: 'loss', shape: [O, 1], layer: T + 1 })
  }

  // target + loss + sink
  addNode({ id: 'src:Y', kind: 'source', layer: T + 2, inputs: [], outputs: ['Y'] })
  addEdge({ id: 'Y', name: 'y', role: 'target', from: 'src:Y', to: 'loss', shape: [O, 1], layer: T + 2 })
  addNode({ id: 'loss', kind: 'loss', layer: T + 2, inputs: ['Yhat', 'Y'], outputs: ['L'], meta: { loss: cfg.loss } })
  topoOrder.push('loss')
  addEdge({ id: 'L', name: 'L', role: 'loss', from: 'loss', to: 'sink:L', shape: [1, 1], layer: T + 2 })
  addNode({ id: 'sink:L', kind: 'sink', layer: T + 2, inputs: ['L'], outputs: [] })

  const config: NetworkConfig = {
    inputSize: I,
    hidden: [H],
    outputSize: O,
    activation: 'tanh',
    outputActivation: cfg.outputActivation,
    loss: cfg.loss,
    seed: cfg.seed,
    weightScale: cfg.weightScale,
  }
  return { nodes, edges, topoOrder, config, layerSizes: [I, H, O], params, family: 'rnn', seqLen: T }
}

/**
 * Tiny synthetic "remember the first input" sequence task: each sample is T
 * random steps; the target is the first step's value — a long-range dependency
 * that only learns if the gradient survives all the way back to t=1. The data
 * itself is unimportant; the mechanism is the point.
 */
export function generateRnnDataset(cfg: RnnConfig): Sample[] {
  const rand = mulberry32((cfg.seed ^ 0x51ed270b) >>> 0)
  const { inputSize: I, seqLen: T } = cfg
  const samples: Sample[] = []
  for (let n = 0; n < 16; n++) {
    const x: number[] = []
    for (let i = 0; i < T * I; i++) x.push(rand() * 2 - 1)
    const first = x[0]
    const y = cfg.outputActivation === 'sigmoid' ? [first > 0 ? 1 : 0] : [first]
    samples.push({ x, y })
  }
  return samples
}
