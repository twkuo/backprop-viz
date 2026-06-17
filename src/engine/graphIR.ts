import type { ActKind } from './activations'
import type { LossKind } from './losses'
import type { Shape } from './tensor'
import { toSup } from './format'

/**
 * Computational-graph IR at tensor (layer-op) granularity.
 * Vertices are functions; edges are variables/parameters carrying tensors.
 * This IR is the single source of truth: the layer view renders it 1:1 and the
 * neuron view is an indexed expansion of the same edges.
 */
export type OpKind = 'source' | 'matmul' | 'add' | 'addbias' | 'activation' | 'loss' | 'sink'
export type EdgeRole = 'data' | 'param' | 'target' | 'loss'

export interface OpNode {
  id: string
  kind: OpKind
  /** 0 for input-side sources, 1..L for layers, L+1 for loss/sink. */
  layer: number
  /** Ordered input edge ids. matmul: [dataIn, W]; addbias: [dataIn, b]; loss: [yhat, y]. */
  inputs: string[]
  /** Output edge ids (exactly one for real ops). */
  outputs: string[]
  meta?: { activation?: ActKind; loss?: LossKind }
}

export interface VarEdge {
  id: string
  /** Display name, e.g. 'W¹', 'z′¹', 'a¹', 'ŷ'. */
  name: string
  role: EdgeRole
  from: string
  to: string
  shape: Shape
  /** 1-based layer this edge belongs to (0 for X/Y/L bookkeeping). */
  layer: number
  /**
   * The trainable parameter this edge reads. Defaults to the edge id (feedforward:
   * one edge per param). RNN shared weights have many edges (Whh@1..Whh@T) mapping
   * to one name ('W_hh'); their gradients sum into that one parameter.
   */
  param?: string
}

/** One trainable parameter; drives initNetwork (one tensor per unique name). */
export interface ParamSpec {
  name: string
  shape: Shape
  /**
   * 'he'/'xavier'/'bias' use fanIn/fanOut; 'std' uses an explicit std;
   * 'identity' sets a deterministic std·I (RNN W_hh — exact spectral radius).
   */
  init: 'he' | 'xavier' | 'bias' | 'std' | 'identity'
  fanIn: number
  fanOut: number
  /** Explicit standard deviation for init:'std', or the diagonal value for 'identity'. */
  std?: number
}

/** The trainable-parameter name an edge reads. */
export function paramOf(e: VarEdge): string {
  return e.param ?? e.id
}

export interface NetworkConfig {
  inputSize: number
  hidden: number[]
  outputSize: number
  /** Hidden-layer activation. */
  activation: Exclude<ActKind, 'linear'>
  /** Output activation: linear (regression) or sigmoid (binary classification). */
  outputActivation: 'linear' | 'sigmoid'
  loss: LossKind
  seed: number
  /** Multiplier on the He/Xavier init std (default 1). >1 to demonstrate exploding gradients. */
  weightScale?: number
}

export interface GraphIR {
  nodes: Map<string, OpNode>
  edges: Map<string, VarEdge>
  /** Real (non-source/sink) op ids in forward order. */
  topoOrder: string[]
  config: NetworkConfig
  /** [inputSize, ...hidden, outputSize] */
  layerSizes: number[]
  /** One spec per unique trainable parameter, in init (RNG draw) order. */
  params: ParamSpec[]
  /** Which builder produced this IR — feedforward chain vs unrolled RNN. */
  family: 'ff' | 'rnn'
  /** Number of time steps T (RNN only). */
  seqLen?: number
}

export function edgeIds(l: number) {
  return { W: `W${l}`, b: `b${l}`, Zp: `Zp${l}`, Z: `Z${l}`, A: `A${l}` }
}

export function buildGraphIR(config: NetworkConfig): GraphIR {
  const nodes = new Map<string, OpNode>()
  const edges = new Map<string, VarEdge>()
  const topoOrder: string[] = []
  const params: ParamSpec[] = []
  const layerSizes = [config.inputSize, ...config.hidden, config.outputSize]
  const L = layerSizes.length - 1 // number of weight layers
  const wInit: 'he' | 'xavier' = config.activation === 'relu' ? 'he' : 'xavier'

  const addNode = (n: OpNode) => nodes.set(n.id, n)
  const addEdge = (e: VarEdge) => edges.set(e.id, e)

  addNode({ id: 'src:X', kind: 'source', layer: 0, inputs: [], outputs: ['X'] })
  addEdge({
    id: 'X',
    name: 'x',
    role: 'data',
    from: 'src:X',
    to: 'matmul1',
    shape: [config.inputSize, 1],
    layer: 0,
  })

  let prevDataEdge = 'X'
  for (let l = 1; l <= L; l++) {
    const nIn = layerSizes[l - 1]
    const nOut = layerSizes[l]
    const ids = edgeIds(l)
    const isLast = l === L
    const hasAct = !isLast || config.outputActivation === 'sigmoid'
    const actKind: ActKind = isLast ? 'sigmoid' : config.activation
    const postBiasEdge = hasAct ? ids.Z : 'Yhat'
    const postActEdge = isLast ? 'Yhat' : ids.A

    // parameter sources (push specs in W-then-b order to preserve the RNG draw sequence)
    addNode({ id: `src:W${l}`, kind: 'source', layer: l, inputs: [], outputs: [ids.W] })
    addEdge({
      id: ids.W,
      name: `W${toSup(l)}`,
      role: 'param',
      from: `src:W${l}`,
      to: `matmul${l}`,
      shape: [nOut, nIn],
      layer: l,
    })
    params.push({ name: ids.W, shape: [nOut, nIn], init: wInit, fanIn: nIn, fanOut: nOut })
    addNode({ id: `src:b${l}`, kind: 'source', layer: l, inputs: [], outputs: [ids.b] })
    addEdge({
      id: ids.b,
      name: `b${toSup(l)}`,
      role: 'param',
      from: `src:b${l}`,
      to: `bias${l}`,
      shape: [nOut, 1],
      layer: l,
    })
    params.push({ name: ids.b, shape: [nOut, 1], init: 'bias', fanIn: nOut, fanOut: 1 })

    // matmul
    addNode({
      id: `matmul${l}`,
      kind: 'matmul',
      layer: l,
      inputs: [prevDataEdge, ids.W],
      outputs: [ids.Zp],
    })
    topoOrder.push(`matmul${l}`)
    addEdge({
      id: ids.Zp,
      name: `z′${toSup(l)}`,
      role: 'data',
      from: `matmul${l}`,
      to: `bias${l}`,
      shape: [nOut, 1],
      layer: l,
    })

    // add bias
    addNode({
      id: `bias${l}`,
      kind: 'addbias',
      layer: l,
      inputs: [ids.Zp, ids.b],
      outputs: [postBiasEdge],
    })
    topoOrder.push(`bias${l}`)

    if (hasAct) {
      addEdge({
        id: ids.Z,
        name: `z${toSup(l)}`,
        role: 'data',
        from: `bias${l}`,
        to: `act${l}`,
        shape: [nOut, 1],
        layer: l,
      })
      addNode({
        id: `act${l}`,
        kind: 'activation',
        layer: l,
        inputs: [ids.Z],
        outputs: [postActEdge],
        meta: { activation: actKind },
      })
      topoOrder.push(`act${l}`)
      addEdge({
        id: postActEdge,
        name: isLast ? 'ŷ' : `a${toSup(l)}`,
        role: 'data',
        from: `act${l}`,
        to: isLast ? 'loss' : `matmul${l + 1}`,
        shape: [nOut, 1],
        layer: l,
      })
      prevDataEdge = postActEdge
    } else {
      // linear output: the post-bias edge IS ŷ
      addEdge({
        id: 'Yhat',
        name: 'ŷ',
        role: 'data',
        from: `bias${l}`,
        to: 'loss',
        shape: [nOut, 1],
        layer: l,
      })
      prevDataEdge = 'Yhat'
    }
  }

  // target + loss + sink
  addNode({ id: 'src:Y', kind: 'source', layer: L + 1, inputs: [], outputs: ['Y'] })
  addEdge({
    id: 'Y',
    name: 'y',
    role: 'target',
    from: 'src:Y',
    to: 'loss',
    shape: [config.outputSize, 1],
    layer: L + 1,
  })
  addNode({
    id: 'loss',
    kind: 'loss',
    layer: L + 1,
    inputs: ['Yhat', 'Y'],
    outputs: ['L'],
    meta: { loss: config.loss },
  })
  topoOrder.push('loss')
  addEdge({
    id: 'L',
    name: 'L',
    role: 'loss',
    from: 'loss',
    to: 'sink:L',
    shape: [1, 1],
    layer: L + 1,
  })
  addNode({ id: 'sink:L', kind: 'sink', layer: L + 1, inputs: ['L'], outputs: [] })

  return { nodes, edges, topoOrder, config, layerSizes, params, family: 'ff' }
}

/** Number of weight layers (hidden + output). */
export function numLayers(ir: GraphIR): number {
  return ir.layerSizes.length - 1
}

/** The activation kind applied after layer l, or null when the output is linear. */
export function layerActivation(ir: GraphIR, l: number): ActKind | null {
  const node = ir.nodes.get(`act${l}`)
  return node?.meta?.activation ?? null
}

/** Id of the post-activation data edge leaving layer l (input edge of layer l+1). */
export function layerOutputEdge(ir: GraphIR, l: number): string {
  if (l === 0) return 'X'
  if (l === numLayers(ir)) return 'Yhat'
  return `A${l}`
}

/** Id of the post-bias (pre-activation) edge of layer l: 'Z{l}' or 'Yhat' for linear output. */
export function layerPreActEdge(ir: GraphIR, l: number): string {
  return ir.nodes.get(`act${l}`) ? `Z${l}` : 'Yhat'
}
