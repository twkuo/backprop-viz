import type { GraphIR } from '../engine/graphIR'
import { layerOutputEdge, layerPreActEdge, numLayers } from '../engine/graphIR'
import type { Trace } from '../engine/trace'
import { ACTIVATIONS } from '../engine/activations'
import { LOSSES } from '../engine/losses'
import { formatNum, toSub, toSup } from '../engine/format'
import type { VisEdge, VisGraph, VisNode } from './visTypes'
import {
  explainActForwardNeuron,
  explainLossForward,
  explainSumForwardNeuron,
  explainTensorForward,
  sumForwardData,
  type ExplanationLine,
} from './explain'

/**
 * Provenance shown in the Inspector: for a variable (edge) — which function
 * produced it and who consumes it; for a function (vertex) — its inputs,
 * output and formula with the current numbers substituted.
 */
export interface NodeCard {
  title: string
  kindText: string
  inputs: string[]
  output: string | null
  formulaLines: ExplanationLine[]
  backwardRule?: string
}

export interface EdgeProvenance {
  /** One line: where this variable comes from. */
  producedBy: string
  /** Formula of the producing function, numbers substituted ([] for sources). */
  formulaLines: ExplanationLine[]
  /** One line per consumer: where this variable is used. */
  usedBy: string[]
}

// ---------------------------------------------------------------------------
// Shared naming helpers
// ---------------------------------------------------------------------------

function neuronLoc(n: { layer: number; index: number }, ir: GraphIR): string {
  const L = numLayers(ir)
  return n.layer === L ? 'output layer' : `layer ${n.layer}`
}

/** Human name of the function a vis node represents, e.g. 'Σ — layer 1, neuron 2'. */
export function nodeFnName(ir: GraphIR, visGraph: VisGraph, nodeId: string): string {
  const node = visGraph.nodeById.get(nodeId)
  if (!node) return nodeId
  if (node.neuron && node.id.startsWith('sum:')) {
    return `Σ (weighted sum) — ${neuronLoc(node.neuron, ir)}, neuron ${node.neuron.index + 1}`
  }
  if (node.neuron && node.id.startsWith('act:')) {
    const op = ir.nodes.get(node.irOpIds[0])!
    const act = ACTIVATIONS[op.meta!.activation!]
    return `${act.symbol} (activation) — ${neuronLoc(node.neuron, ir)}, neuron ${node.neuron.index + 1}`
  }
  const opId = node.irOpIds[0] ?? node.id
  const op = ir.nodes.get(opId)
  if (op) {
    switch (op.kind) {
      case 'matmul':
        return ir.family === 'rnn' ? 'MatMul' : `MatMul — layer ${op.layer}`
      case 'add':
        return 'Add (+) — input term + recurrent term'
      case 'addbias':
        return ir.family === 'rnn' ? '+ bias' : `+ b${toSup(op.layer)} — layer ${op.layer}`
      case 'activation':
        return `${ACTIVATIONS[op.meta!.activation!].symbol} (activation) — ${op.layer === numLayers(ir) ? 'output layer' : `layer ${op.layer}`}`
      case 'loss':
        return `${LOSSES[op.meta!.loss!].displayName} loss`
      default:
        break
    }
  }
  return node.label || nodeId
}

// ---------------------------------------------------------------------------
// Edge provenance
// ---------------------------------------------------------------------------

export function edgeProvenance(
  ir: GraphIR,
  trace: Trace,
  visGraph: VisGraph,
  edge: VisEdge,
): EdgeProvenance {
  const from = visGraph.nodeById.get(edge.from)
  const producer = producedByOf(ir, trace, visGraph, edge, from)
  return { ...producer, usedBy: usedByOf(ir, visGraph, edge) }
}

function producedByOf(
  ir: GraphIR,
  trace: Trace,
  visGraph: VisGraph,
  edge: VisEdge,
  from: VisNode | undefined,
): { producedBy: string; formulaLines: ExplanationLine[] } {
  if (!from) return { producedBy: '—', formulaLines: [] }

  // sources
  if (edge.role === 'param') {
    return {
      producedBy:
        'Trainable parameter — initialized randomly (seeded), then updated by every SGD step: θ ← θ − η·∂L/∂θ.',
      formulaLines: [],
    }
  }
  if (edge.role === 'target') {
    return {
      producedBy: 'Training target y — read from the current sample. A constant: no gradient.',
      formulaLines: [],
    }
  }
  if (from.id === 'src:X' || from.id.startsWith('in:')) {
    return {
      producedBy: 'Input feature — read from the current training sample (not computed by the network).',
      formulaLines: [],
    }
  }

  // a branch after a fork: same variable, produced upstream of the junction
  if (from.kind === 'junction') {
    const mainEdge = visGraph.edgeById.get(`${edge.irEdgeId}@${edge.cell![0]},0`)
    const realFrom = mainEdge ? visGraph.nodeById.get(mainEdge.from) : undefined
    const upstream = producedByOf(ir, trace, visGraph, edge, realFrom)
    return {
      producedBy: `Branch copy of ${edge.name} after the fork — same value flows into every consumer. ${upstream.producedBy.startsWith('Input') ? upstream.producedBy : `Originally: ${lowerFirst(upstream.producedBy)}`}`,
      formulaLines: upstream.formulaLines,
    }
  }

  // produced by a neuron-view Σ / σ vertex
  if (from.neuron && from.id.startsWith('sum:')) {
    const { layer: l } = from.neuron
    const e = explainSumForwardNeuron(sumForwardData(ir, trace, l, from.neuron.index))
    return {
      producedBy: `Output of ${nodeFnName(ir, visGraph, from.id)}.`,
      formulaLines: e.lines,
    }
  }
  if (from.neuron && from.id.startsWith('act:')) {
    const { layer: l, index: j } = from.neuron
    const op = ir.nodes.get(`act${l}`)!
    const kind = op.meta!.activation!
    const preActEdgeId = layerPreActEdge(ir, l)
    const outEdgeId = layerOutputEdge(ir, l)
    const e = explainActForwardNeuron(
      l,
      j,
      kind,
      trace.values.get(preActEdgeId)!.data[j],
      trace.values.get(outEdgeId)!.data[j],
      l === numLayers(ir),
    )
    return {
      producedBy: `Output of ${nodeFnName(ir, visGraph, from.id)}.`,
      formulaLines: e.lines,
    }
  }

  // produced by a layer-view op (or the loss vertex in either view)
  const opId = from.irOpIds[0]
  if (opId && ir.nodes.get(opId) && ir.nodes.get(opId)!.kind !== 'source') {
    const e =
      opId === 'loss' ? explainLossForward(ir, trace) : explainTensorForward(ir, trace, opId)
    return {
      producedBy: `Output of ${nodeFnName(ir, visGraph, from.id)}.`,
      formulaLines: e.lines,
    }
  }
  return { producedBy: '—', formulaLines: [] }
}

function usedByOf(ir: GraphIR, visGraph: VisGraph, edge: VisEdge): string[] {
  const to = visGraph.nodeById.get(edge.to)
  if (!to) return []

  if (to.kind === 'junction') {
    const consumers = visGraph.edges.filter((e) => e.from === to.id).length
    const layer = edge.layer + 1
    return [
      `Fans out to all ${consumers} neurons of layer ${layer} — on the way back, the gradients from every branch ADD here: ∂L/∂${edge.name} = Σⱼ wⱼ·δⱼ.`,
    ]
  }
  if (to.neuron && to.id.startsWith('sum:')) {
    const j = to.neuron.index
    const name = nodeFnName(ir, visGraph, to.id)
    if (edge.role === 'param') {
      return edge.irEdgeId.startsWith('W')
        ? [`Input to ${name}: multiplies ${edge.layer === 1 ? 'x' : 'a'}${toSub(edge.cell![1] + 1)} inside the weighted sum.`]
        : [`Input to ${name}: added as the bias term.`]
    }
    return [
      `Input to ${name}: multiplied by w${toSub(j + 1)}${toSub(edge.cell![0] + 1)} inside the weighted sum.`,
    ]
  }
  if (to.neuron && to.id.startsWith('act:')) {
    return [`Input to ${nodeFnName(ir, visGraph, to.id)} — squashed elementwise.`]
  }
  if (to.id === 'sink:L') {
    return ['End of the graph. Backpropagation starts here, seeding ∂L/∂L = 1.']
  }
  const opId = to.irOpIds[0]
  const op = opId ? ir.nodes.get(opId) : undefined
  if (op) {
    switch (op.kind) {
      case 'matmul':
        return [
          edge.role === 'param'
            ? `Input to ${nodeFnName(ir, visGraph, to.id)}: the weight matrix of the product.`
            : `Input to ${nodeFnName(ir, visGraph, to.id)}: multiplied by ${ir.edges.get(op.inputs[1])!.name}.`,
        ]
      case 'add':
        return [`Input to ${nodeFnName(ir, visGraph, to.id)}: summed with the other term.`]
      case 'addbias':
        return [
          edge.role === 'param'
            ? `Input to ${nodeFnName(ir, visGraph, to.id)}: added as the bias.`
            : `Input to ${nodeFnName(ir, visGraph, to.id)}.`,
        ]
      case 'activation':
        return [`Input to ${nodeFnName(ir, visGraph, to.id)} — squashed elementwise.`]
      case 'loss':
        return [
          edge.role === 'target'
            ? `Input to the ${nodeFnName(ir, visGraph, to.id)}: the value ŷ is compared against.`
            : `Input to the ${nodeFnName(ir, visGraph, to.id)}: compared against the target y.`,
        ]
      default:
        break
    }
  }
  return []
}

function lowerFirst(s: string): string {
  return s.charAt(0).toLowerCase() + s.slice(1)
}

// ---------------------------------------------------------------------------
// Node cards
// ---------------------------------------------------------------------------

export function nodeCard(
  ir: GraphIR,
  trace: Trace,
  visGraph: VisGraph,
  node: VisNode,
): NodeCard | null {
  // neuron-view Σ
  if (node.neuron && node.id.startsWith('sum:')) {
    const { layer: l, index: j } = node.neuron
    const d = sumForwardData(ir, trace, l, j)
    const jn = toSub(j + 1)
    const inputs = [
      ...d.weights.map((w) => `${d.inSym(w.i)} = ${formatNum(w.a)}`),
      ...d.weights.map((w) => `w${jn}${toSub(w.i + 1)} = ${formatNum(w.w)}  (parameter)`),
      `b${jn} = ${formatNum(d.b)}  (parameter)`,
    ]
    return {
      title: nodeFnName(ir, visGraph, node.id),
      kindText: 'Multiplies each incoming activation by its weight, adds them up with the bias.',
      inputs,
      output: `${d.zSym} = ${formatNum(d.z)}`,
      formulaLines: explainSumForwardNeuron(d).lines,
      backwardRule: `Backward: ∂L/∂w = δ·a,  ∂L/∂b = δ,  ∂L/∂a += w·δ   (δ = ∂L/∂${d.zSym})`,
    }
  }
  // neuron-view σ
  if (node.neuron && node.id.startsWith('act:')) {
    const { layer: l, index: j } = node.neuron
    const op = ir.nodes.get(`act${l}`)!
    const kind = op.meta!.activation!
    const act = ACTIVATIONS[kind]
    const isOut = l === numLayers(ir)
    const preActEdgeId = layerPreActEdge(ir, l)
    const outEdgeId = layerOutputEdge(ir, l)
    const z = trace.values.get(preActEdgeId)!.data[j]
    const a = trace.values.get(outEdgeId)!.data[j]
    const zSym = isOut ? 'z' : `z${toSub(j + 1)}`
    const aSym = isOut ? 'ŷ' : `a${toSub(j + 1)}`
    return {
      title: nodeFnName(ir, visGraph, node.id),
      kindText: `Applies ${act.displayName} to the weighted sum — the nonlinearity.`,
      inputs: [`${zSym} = ${formatNum(z)}`],
      output: `${aSym} = ${formatNum(a)}`,
      formulaLines: explainActForwardNeuron(l, j, kind, z, a, isOut).lines,
      backwardRule: `Backward: ∂L/∂${zSym} = ∂L/∂${aSym} · ${act.symbol}′(${zSym}),  with ${act.derivFormula}`,
    }
  }
  // op vertices (layer view) + the loss vertex in both views
  if (node.kind === 'op') {
    const opId = node.irOpIds[0]
    const op = ir.nodes.get(opId)
    if (!op) return null
    const inputs = op.inputs.map((eid) => describeTensorEdge(ir, trace, eid))
    const output = op.outputs[0] ? describeTensorEdge(ir, trace, op.outputs[0]) : null
    const e = opId === 'loss' ? explainLossForward(ir, trace) : explainTensorForward(ir, trace, opId)
    let backwardRule: string | undefined
    const out = op.outputs[0] ? ir.edges.get(op.outputs[0])!.name : ''
    switch (op.kind) {
      case 'matmul': {
        const [dataIn, wIn] = op.inputs.map((id) => ir.edges.get(id)!.name)
        backwardRule = `Backward: ∂L/∂${wIn} = ∂L/∂${out}·(${dataIn})ᵀ,  ∂L/∂${dataIn} = (${wIn})ᵀ·∂L/∂${out}`
        break
      }
      case 'add':
      case 'addbias':
        backwardRule = `Backward: + distributes the gradient unchanged to both inputs.`
        break
      case 'activation': {
        const act = ACTIVATIONS[op.meta!.activation!]
        backwardRule = `Backward: ∂L/∂${ir.edges.get(op.inputs[0])!.name} = ∂L/∂${out} ⊙ ${act.symbol}′,  with ${act.derivFormula}`
        break
      }
      case 'loss':
        backwardRule = `Backward: ${LOSSES[op.meta!.loss!].gradFormula}`
        break
      default:
        break
    }
    return {
      title: nodeFnName(ir, visGraph, node.id),
      kindText:
        op.kind === 'loss'
          ? 'Measures how far the prediction ŷ is from the target y. Its output L is what backprop minimizes.'
          : op.kind === 'matmul'
            ? 'Matrix product: every output entry is a weighted sum of the inputs.'
            : op.kind === 'add'
              ? 'Sums two terms: the input contribution Wxh·x and the recurrent contribution Whh·h.'
              : op.kind === 'addbias'
                ? 'Adds the bias vector elementwise.'
                : 'Applies the activation elementwise.',
      inputs,
      output,
      formulaLines: e.lines,
      backwardRule,
    }
  }
  return null
}

function describeTensorEdge(ir: GraphIR, trace: Trace, edgeId: string): string {
  const e = ir.edges.get(edgeId)!
  const t = trace.values.get(edgeId)
  if (!t) return e.name
  if (t.data.length === 1) return `${e.name} = ${formatNum(t.data[0])}`
  return `${e.name}  [${t.shape[0]}×${t.shape[1]}]`
}
