import type { GraphIR } from './graphIR'
import { paramOf } from './graphIR'
import type { Network } from './network'
import type { Tensor } from './tensor'
import { add, colVector, get, mapTensor, matmul, scalarTensor, zeros } from './tensor'
import { ACTIVATIONS } from './activations'
import { LOSSES } from './losses'

export interface Sample {
  x: number[]
  y: number[]
}

export interface ForwardResult {
  /** Tensor per edge id — every edge in the IR gets a value. */
  values: Map<string, Tensor>
  loss: number
}

/** Forward pass as a traversal of the IR, recording every intermediate edge value. */
export function runForward(ir: GraphIR, net: Network, sample: Sample): ForwardResult {
  const values = new Map<string, Tensor>()
  values.set('Y', colVector(sample.y))
  if (ir.family === 'rnn') {
    // sample.x is the flattened sequence (T blocks of inputSize); h₀ = 0
    const I = ir.config.inputSize
    const H = ir.layerSizes[1]
    for (let t = 1; t <= ir.seqLen!; t++) {
      values.set(`x@${t}`, colVector(sample.x.slice((t - 1) * I, t * I)))
    }
    values.set('h@0', zeros(H, 1))
  } else {
    values.set('X', colVector(sample.x))
  }
  // Seed every parameter edge from its trainable tensor. This is the single
  // source of param values — shared RNN weights (many edges, one tensor) all
  // read the same tensor here, which is also what makes their gradient-check work.
  for (const e of ir.edges.values()) {
    if (e.role !== 'param') continue
    const p = net.params.get(paramOf(e))!
    values.set(e.id, { shape: p.shape, data: p.data.slice() })
  }

  let loss = 0
  for (const opId of ir.topoOrder) {
    const op = ir.nodes.get(opId)!
    switch (op.kind) {
      case 'matmul': {
        const [dataIn, wIn] = op.inputs
        values.set(op.outputs[0], matmul(values.get(wIn)!, values.get(dataIn)!))
        break
      }
      case 'add': {
        const [a, b] = op.inputs
        values.set(op.outputs[0], add(values.get(a)!, values.get(b)!))
        break
      }
      case 'addbias': {
        const [dataIn, bIn] = op.inputs
        values.set(op.outputs[0], add(values.get(dataIn)!, values.get(bIn)!))
        break
      }
      case 'activation': {
        const act = ACTIVATIONS[op.meta!.activation!]
        values.set(op.outputs[0], mapTensor(values.get(op.inputs[0])!, act.fn))
        break
      }
      case 'loss': {
        const lossDef = LOSSES[op.meta!.loss!]
        const yhat = values.get(op.inputs[0])!
        const y = values.get(op.inputs[1])!
        loss = 0
        for (let i = 0; i < yhat.data.length; i++) {
          loss += lossDef.fn(get(yhat, i, 0), get(y, i, 0))
        }
        values.set('L', scalarTensor(loss))
        break
      }
      default:
        throw new Error(`runForward: unexpected op kind ${op.kind}`)
    }
  }
  return { values, loss }
}
