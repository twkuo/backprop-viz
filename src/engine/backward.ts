import type { GraphIR } from './graphIR'
import type { Tensor } from './tensor'
import { get, hadamard, mapTensor, matmul, scalarTensor, transpose, zeros } from './tensor'
import { ACTIVATIONS } from './activations'
import { LOSSES } from './losses'

/**
 * One backward event = "this op computes the gradient for this input edge".
 * The ordered event list is the raw material for both views' animation timelines.
 */
export type EventKind =
  | 'seed'
  | 'loss-input'
  | 'act-input'
  | 'add-pass-a'
  | 'add-pass-b'
  | 'bias-param'
  | 'bias-pass'
  | 'matmul-param'
  | 'matmul-pass'

export interface TensorEvent {
  kind: EventKind
  opId: string
  /** Edge receiving its gradient in this event. */
  targetEdgeId: string
  /** Already-known output gradient being consumed. */
  upstreamEdgeId: string
}

export interface BackwardResult {
  /** ∂L/∂(edge) per edge id — every edge including X (pedagogically shown). */
  grads: Map<string, Tensor>
  events: TensorEvent[]
}

/** Backward pass over the IR in reverse topological order. */
export function runBackward(ir: GraphIR, values: Map<string, Tensor>): BackwardResult {
  const grads = new Map<string, Tensor>()
  const events: TensorEvent[] = []

  grads.set('L', scalarTensor(1))
  events.push({ kind: 'seed', opId: 'sink:L', targetEdgeId: 'L', upstreamEdgeId: 'L' })

  for (const opId of [...ir.topoOrder].reverse()) {
    const op = ir.nodes.get(opId)!
    const outEdge = op.outputs[0]
    const dOut = grads.get(outEdge)
    if (!dOut) throw new Error(`runBackward: missing upstream grad for ${outEdge}`)

    switch (op.kind) {
      case 'loss': {
        const lossDef = LOSSES[op.meta!.loss!]
        const yhatEdge = op.inputs[0]
        const yhat = values.get(yhatEdge)!
        const y = values.get(op.inputs[1])!
        const d = zeros(yhat.shape[0], 1)
        for (let i = 0; i < d.data.length; i++) {
          d.data[i] = lossDef.dYhat(get(yhat, i, 0), get(y, i, 0))
        }
        grads.set(yhatEdge, d)
        events.push({ kind: 'loss-input', opId, targetEdgeId: yhatEdge, upstreamEdgeId: 'L' })
        break
      }
      case 'activation': {
        const act = ACTIVATIONS[op.meta!.activation!]
        const inEdge = op.inputs[0]
        const z = values.get(inEdge)!
        grads.set(inEdge, hadamard(dOut, mapTensor(z, act.deriv)))
        events.push({ kind: 'act-input', opId, targetEdgeId: inEdge, upstreamEdgeId: outEdge })
        break
      }
      case 'add': {
        // out = a + b → gradient distributes unchanged to both inputs
        const [a, b] = op.inputs
        grads.set(a, { shape: dOut.shape, data: dOut.data.slice() })
        events.push({ kind: 'add-pass-a', opId, targetEdgeId: a, upstreamEdgeId: outEdge })
        grads.set(b, { shape: dOut.shape, data: dOut.data.slice() })
        events.push({ kind: 'add-pass-b', opId, targetEdgeId: b, upstreamEdgeId: outEdge })
        break
      }
      case 'addbias': {
        const [dataIn, bIn] = op.inputs
        grads.set(bIn, { shape: dOut.shape, data: dOut.data.slice() })
        events.push({ kind: 'bias-param', opId, targetEdgeId: bIn, upstreamEdgeId: outEdge })
        grads.set(dataIn, { shape: dOut.shape, data: dOut.data.slice() })
        events.push({ kind: 'bias-pass', opId, targetEdgeId: dataIn, upstreamEdgeId: outEdge })
        break
      }
      case 'matmul': {
        const [dataIn, wIn] = op.inputs
        grads.set(wIn, matmul(dOut, transpose(values.get(dataIn)!)))
        events.push({ kind: 'matmul-param', opId, targetEdgeId: wIn, upstreamEdgeId: outEdge })
        grads.set(dataIn, matmul(transpose(values.get(wIn)!), dOut))
        events.push({ kind: 'matmul-pass', opId, targetEdgeId: dataIn, upstreamEdgeId: outEdge })
        break
      }
      default:
        throw new Error(`runBackward: unexpected op kind ${op.kind}`)
    }
  }
  return { grads, events }
}
