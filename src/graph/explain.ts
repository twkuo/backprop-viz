import type { GraphIR } from '../engine/graphIR'
import type { Trace } from '../engine/trace'
import { ACTIVATIONS, type ActKind } from '../engine/activations'
import { LOSSES } from '../engine/losses'
import { formatNum, parenNum, toSub, toSup } from '../engine/format'

export interface ExplanationPart {
  text: string
  role: 'plain' | 'upstream' | 'local' | 'result'
}
export interface ExplanationLine {
  parts: ExplanationPart[]
}
export interface Explanation {
  title: string
  lines: ExplanationLine[]
  note?: string
}

export const pl = (text: string): ExplanationPart => ({ text, role: 'plain' })
export const up = (text: string): ExplanationPart => ({ text, role: 'upstream' })
export const loc = (text: string): ExplanationPart => ({ text, role: 'local' })
export const res = (text: string): ExplanationPart => ({ text, role: 'result' })
export const line = (...parts: ExplanationPart[]): ExplanationLine => ({ parts })

const shape = (t: { shape: readonly [number, number] }) => `[${t.shape[0]}×${t.shape[1]}]`

/** Substituted derivative text for one activation at z, e.g. 'σ(z)·(1−σ(z)) = 0.235'. */
export function actDerivSubst(kind: ActKind, z: number): { rule: string; value: number } {
  const act = ACTIVATIONS[kind]
  const d = act.deriv(z)
  switch (kind) {
    case 'sigmoid': {
      const s = act.fn(z)
      return { rule: `σ(z)·(1−σ(z)) = ${parenNum(s)}·${parenNum(1 - s)}`, value: d }
    }
    case 'tanh': {
      const t = act.fn(z)
      return { rule: `1 − tanh²(z) = 1 − ${parenNum(t)}²`, value: d }
    }
    case 'relu':
      return { rule: z > 0 ? `1  (z = ${formatNum(z)} > 0)` : `0  (z = ${formatNum(z)} ≤ 0)`, value: d }
    case 'linear':
      return { rule: '1', value: 1 }
  }
}

// ---------------------------------------------------------------------------
// Shared scalar steps
// ---------------------------------------------------------------------------

export function explainSeed(): Explanation {
  return {
    title: 'Start at the loss',
    lines: [line(res('∂L/∂L'), pl(' = '), res('1'))],
    note: 'Backpropagation seeds the chain rule: the gradient of the loss with respect to itself is 1. Now we walk the graph backwards.',
  }
}

export function explainLossBackward(ir: GraphIR, trace: Trace): Explanation {
  const lossDef = LOSSES[ir.config.loss]
  const yhat = trace.values.get('Yhat')!.data[0]
  const y = trace.values.get('Y')!.data[0]
  const g = trace.grads.get('Yhat')!.data[0]
  const subst =
    ir.config.loss === 'mse'
      ? `2·(${formatNum(yhat)} − ${formatNum(y)})`
      : `(${formatNum(yhat)} − ${formatNum(y)}) / (${formatNum(yhat)}·${formatNum(1 - yhat)})`
  return {
    title: `Backward through the loss (${lossDef.displayName})`,
    lines: [
      line(pl(lossDef.gradFormula)),
      line(res('∂L/∂ŷ'), pl(` = ${subst} = `), res(formatNum(g))),
    ],
    note:
      ir.config.loss === 'bce'
        ? 'This looks ugly — but watch the next step: the sigmoid derivative will cancel the denominator.'
        : undefined,
  }
}

export function explainLossForward(ir: GraphIR, trace: Trace): Explanation {
  const lossDef = LOSSES[ir.config.loss]
  const yhat = trace.values.get('Yhat')!.data[0]
  const y = trace.values.get('Y')!.data[0]
  return {
    title: `Forward: compute the loss (${lossDef.displayName})`,
    lines: [
      line(pl(lossDef.formula)),
      line(
        res('L'),
        pl(
          ir.config.loss === 'mse'
            ? ` = (${formatNum(yhat)} − ${formatNum(y)})² = `
            : ` = −[${formatNum(y)}·ln ${formatNum(yhat)} + ${formatNum(1 - y)}·ln ${formatNum(1 - yhat)}] = `,
        ),
        res(formatNum(trace.loss)),
      ),
    ],
  }
}

// ---------------------------------------------------------------------------
// Neuron view
// ---------------------------------------------------------------------------

/** Is this σ-step the famous BCE × sigmoid-output cancellation? */
function isBceCancellation(ir: GraphIR, l: number): boolean {
  const L = ir.layerSizes.length - 1
  return l === L && ir.config.loss === 'bce' && ir.config.outputActivation === 'sigmoid'
}

export function explainActBackwardNeuron(
  ir: GraphIR,
  trace: Trace,
  l: number,
  j: number,
  kind: ActKind,
  outEdgeId: string,
  preActEdgeId: string,
): Explanation {
  const isOut = outEdgeId === 'Yhat'
  const aSym = isOut ? 'ŷ' : `a${toSub(j + 1)}`
  const zSym = isOut ? 'z' : `z${toSub(j + 1)}`
  const dA = trace.grads.get(outEdgeId)!.data[j]
  const z = trace.values.get(preActEdgeId)!.data[j]
  const dZ = trace.grads.get(preActEdgeId)!.data[j]
  const act = ACTIVATIONS[kind]
  const { rule, value } = actDerivSubst(kind, z)
  const lines = [
    line(res(`∂L/∂${zSym}`), pl(' = '), up(`∂L/∂${aSym}`), pl(' · '), loc(`${act.symbol}′(${zSym})`)),
    line(loc(`${act.symbol}′(${zSym})`), pl(` = ${rule} = `), loc(formatNum(value))),
    line(
      res(`∂L/∂${zSym}`),
      pl(' = '),
      up(parenNum(dA)),
      pl(' · '),
      loc(parenNum(value)),
      pl(' = '),
      res(formatNum(dZ)),
    ),
  ]
  let note: string | undefined
  if (isBceCancellation(ir, l)) {
    const yhat = trace.values.get('Yhat')!.data[0]
    const y = trace.values.get('Y')!.data[0]
    note = `The cancellation: (ŷ−y)/(ŷ(1−ŷ)) · ŷ(1−ŷ) = ŷ − y = ${formatNum(yhat)} − ${formatNum(y)} = ${formatNum(dZ)}. BCE and sigmoid are made for each other.`
  } else if (kind === 'relu' && z <= 0) {
    note = 'This neuron is inactive (z ≤ 0), so ReLU′ = 0 — it blocks the gradient completely. A "dead" path.'
  }
  return {
    title: `Backward through ${act.symbol} — ${isOut ? 'output' : `layer ${l}`}${isOut ? '' : `, neuron ${j + 1}`}`,
    lines,
    note,
  }
}

export interface SumBackwardData {
  l: number
  j: number
  delta: number
  deltaSym: string
  bGrad: number
  weights: { i: number; w: number; a: number; wGrad: number; contribution: number; runningTotal: number }[]
  inSym: (i: number) => string
  isLastNeuron: boolean
}

export function explainSumBackwardNeuron(d: SumBackwardData): Explanation {
  const jn = toSub(d.j + 1)
  const lines: ExplanationLine[] = [
    line(up(`δ ≡ ∂L/∂${d.deltaSym}`), pl(' = '), up(formatNum(d.delta))),
    line(res(`∂L/∂b${jn}`), pl(' = δ = '), res(formatNum(d.bGrad))),
  ]
  for (const w of d.weights) {
    lines.push(
      line(
        res(`∂L/∂w${jn}${toSub(w.i + 1)}`),
        pl(` = δ · ${d.inSym(w.i)} = `),
        up(parenNum(d.delta)),
        pl('·'),
        loc(parenNum(w.a)),
        pl(' = '),
        res(formatNum(w.wGrad)),
      ),
    )
  }
  for (const w of d.weights) {
    lines.push(
      line(
        res(`∂L/∂${d.inSym(w.i)}`),
        pl(` += w${jn}${toSub(w.i + 1)} · δ = `),
        loc(parenNum(w.w)),
        pl('·'),
        up(parenNum(d.delta)),
        pl(' = '),
        res(formatNum(w.contribution)),
        pl(d.isLastNeuron ? `   → total ${formatNum(w.runningTotal)}` : `   (so far ${formatNum(w.runningTotal)} + …)`),
      ),
    )
  }
  return {
    title: `Backward through Σ — layer ${d.l}, neuron ${d.j + 1}`,
    lines,
    note: d.isLastNeuron
      ? 'Gradients add at forks: each neuron contributes w·δ to its inputs, and this was the last contribution — the totals are final.'
      : 'Gradients add at forks: this neuron adds w·δ to each input. More contributions are still coming from the neurons below.',
  }
}

export interface SumForwardData {
  l: number
  j: number
  zSym: string
  z: number
  b: number
  weights: { i: number; w: number; a: number }[]
  inSym: (i: number) => string
}

/** Collect everything the Σ-forward formula of (layer l, neuron j) needs from the trace. */
export function sumForwardData(ir: GraphIR, trace: Trace, l: number, j: number): SumForwardData {
  const nIn = ir.layerSizes[l - 1]
  const L = ir.layerSizes.length - 1
  const srcEdgeId = l === 1 ? 'X' : `A${l - 1}`
  const preActEdgeId = ir.nodes.get(`act${l}`) ? `Z${l}` : 'Yhat'
  const W = trace.values.get(`W${l}`)!
  const a = trace.values.get(srcEdgeId)!
  return {
    l,
    j,
    zSym: !ir.nodes.get(`act${l}`) && l === L ? 'ŷ' : `z${toSub(j + 1)}`,
    z: trace.values.get(preActEdgeId)!.data[j],
    b: trace.values.get(`b${l}`)!.data[j],
    weights: Array.from({ length: nIn }, (_, i) => ({
      i,
      w: W.data[j * nIn + i],
      a: a.data[i],
    })),
    inSym: (i) => (l === 1 ? `x${toSub(i + 1)}` : `a${toSub(i + 1)}`),
  }
}

export function explainSumForwardNeuron(d: SumForwardData): Explanation {
  const jn = toSub(d.j + 1)
  const symbolic = d.weights.map((w) => `w${jn}${toSub(w.i + 1)}·${d.inSym(w.i)}`).join(' + ')
  const numeric = d.weights.map((w) => `${parenNum(w.w)}·${parenNum(w.a)}`).join(' + ')
  return {
    title: `Forward: weighted sum Σ — layer ${d.l}, neuron ${d.j + 1}`,
    lines: [
      line(res(d.zSym), pl(` = ${symbolic} + b${jn}`)),
      line(res(d.zSym), pl(` = ${numeric} + ${parenNum(d.b)} = `), res(formatNum(d.z))),
    ],
  }
}

export function explainActForwardNeuron(
  l: number,
  j: number,
  kind: ActKind,
  z: number,
  a: number,
  isOut: boolean,
): Explanation {
  const act = ACTIVATIONS[kind]
  const aSym = isOut ? 'ŷ' : `a${toSub(j + 1)}`
  const zSym = isOut ? 'z' : `z${toSub(j + 1)}`
  return {
    title: `Forward: ${act.symbol} — ${isOut ? 'output' : `layer ${l}, neuron ${j + 1}`}`,
    lines: [
      line(res(aSym), pl(` = ${act.symbol}(${zSym}) = ${act.symbol}(${formatNum(z)}) = `), res(formatNum(a))),
    ],
  }
}

// ---------------------------------------------------------------------------
// Layer view (tensor steps)
// ---------------------------------------------------------------------------

export function explainTensorBackward(
  ir: GraphIR,
  trace: Trace,
  kind:
    | 'act-input'
    | 'add-pass-a'
    | 'add-pass-b'
    | 'bias-param'
    | 'bias-pass'
    | 'matmul-param'
    | 'matmul-pass',
  opId: string,
  targetEdgeId: string,
  upstreamEdgeId: string,
): Explanation {
  const op = ir.nodes.get(opId)!
  const l = op.layer
  const target = ir.edges.get(targetEdgeId)!
  const upstream = ir.edges.get(upstreamEdgeId)!
  const tGrad = trace.grads.get(targetEdgeId)!
  const scalarSuffix =
    tGrad.data.length === 1
      ? [line(res(`∂L/∂${target.name}`), pl(' = '), res(formatNum(tGrad.data[0])))]
      : []
  switch (kind) {
    case 'act-input': {
      const actKind = op.meta!.activation!
      const act = ACTIVATIONS[actKind]
      const e: Explanation = {
        title: `Backward through ${act.symbol} — ${targetEdgeId === `Z${l}` && upstreamEdgeId === 'Yhat' ? 'output' : `layer ${l}`}`,
        lines: [
          line(
            res(`∂L/∂${target.name}`),
            pl(' = '),
            up(`∂L/∂${upstream.name}`),
            pl(' ⊙ '),
            loc(`${act.symbol}′(${target.name})`),
          ),
          line(pl(`${shape(tGrad)} ⊙ ${shape(tGrad)}, elementwise · ${act.derivFormula}`)),
          ...scalarSuffix,
        ],
      }
      if (ir.config.loss === 'bce' && upstreamEdgeId === 'Yhat') {
        e.note = 'BCE × sigmoid: the product simplifies to ŷ − y. The messy denominator cancels.'
      } else if (actKind === 'relu') {
        const z = trace.values.get(targetEdgeId)!
        const dead = z.data.filter((v) => v <= 0).length
        if (dead > 0) e.note = `${dead} of ${z.data.length} neurons are inactive (z ≤ 0) — ReLU′ = 0 gates their gradient to zero.`
      }
      return e
    }
    case 'add-pass-a':
    case 'add-pass-b':
      return {
        title: 'Backward through + (add)',
        lines: [
          line(res(`∂L/∂${target.name}`), pl(' = '), up(`∂L/∂${upstream.name}`)),
          ...scalarSuffix,
        ],
        note: 'Addition is a gradient distributor: the upstream gradient flows unchanged to both inputs (here the input term and the recurrent term).',
      }
    case 'bias-param':
    case 'bias-pass':
      return {
        title: `Backward through + b${toSup(l)} — layer ${l}`,
        lines: [
          line(res(`∂L/∂${target.name}`), pl(' = '), up(`∂L/∂${upstream.name}`)),
          ...scalarSuffix,
        ],
        note: 'Addition is a gradient distributor: it passes the upstream gradient through unchanged to both inputs.',
      }
    case 'matmul-param': {
      const dataIn = ir.edges.get(op.inputs[0])!
      return {
        title: `Backward through MatMul — ${ir.family === 'rnn' ? `step ${l}` : `layer ${l}`}: weights`,
        lines: [
          line(
            res(`∂L/∂${target.name}`),
            pl(' = '),
            up(`∂L/∂${upstream.name}`),
            pl(' · '),
            loc(`(${dataIn.name})ᵀ`),
          ),
          line(pl(`${shape(trace.grads.get(upstreamEdgeId)!)} · ${shape(transposed(dataIn.shape))} = ${shape(tGrad)}`)),
          ...scalarSuffix,
        ],
        note: 'Each weight’s gradient is (upstream gradient) × (the activation it multiplied on the way in).',
      }
    }
    case 'matmul-pass': {
      const wEdge = ir.edges.get(op.inputs[1])!
      const recurrent = ir.family === 'rnn' && opId.startsWith('mhh@')
      return {
        title: recurrent
          ? `Backward through Wₕₕ — step ${l}: carry the gradient back one step`
          : `Backward through MatMul — ${ir.family === 'rnn' ? `step ${l}` : `layer ${l}`}: pass to inputs`,
        lines: [
          line(
            res(`∂L/∂${target.name}`),
            pl(' = '),
            loc(`(${wEdge.name})ᵀ`),
            pl(' · '),
            up(`∂L/∂${upstream.name}`),
          ),
          line(pl(`${shape(transposed(wEdge.shape))} · ${shape(trace.grads.get(upstreamEdgeId)!)} = ${shape(tGrad)}`)),
          ...scalarSuffix,
        ],
        note: recurrent
          ? 'This is the BPTT multiply: every step back through time multiplies the gradient by Wₕₕᵀ again. Do it many times and ‖∂L/∂h‖ explodes (‖Wₕₕ‖ > 1) or vanishes (< 1).'
          : 'The transposed weights route the gradient backwards: each input collects w·δ from every neuron it fed.',
      }
    }
  }
}

function transposed(s: readonly [number, number]): { shape: readonly [number, number] } {
  return { shape: [s[1], s[0]] }
}

export function explainTensorForward(ir: GraphIR, trace: Trace, opId: string): Explanation {
  const op = ir.nodes.get(opId)!
  const l = op.layer
  const outEdge = ir.edges.get(op.outputs[0])!
  const outVal = trace.values.get(outEdge.id)!
  const scalarSuffix =
    outVal.data.length === 1
      ? [line(res(outEdge.name), pl(' = '), res(formatNum(outVal.data[0])))]
      : []
  switch (op.kind) {
    case 'matmul': {
      const [dataIn, wIn] = op.inputs.map((id) => ir.edges.get(id)!)
      return {
        title: `Forward: MatMul — layer ${l}`,
        lines: [
          line(res(outEdge.name), pl(' = '), loc(wIn.name), pl(' · '), up(dataIn.name)),
          line(pl(`${shape(trace.values.get(wIn.id)!)} · ${shape(trace.values.get(dataIn.id)!)} = ${shape(outVal)}`)),
          ...scalarSuffix,
        ],
      }
    }
    case 'add': {
      const [a, b] = op.inputs.map((id) => ir.edges.get(id)!)
      return {
        title: 'Forward: add',
        lines: [line(res(outEdge.name), pl(' = '), up(a.name), pl(' + '), up(b.name)), ...scalarSuffix],
      }
    }
    case 'addbias': {
      const [dataIn, bIn] = op.inputs.map((id) => ir.edges.get(id)!)
      return {
        title: `Forward: add bias — layer ${l}`,
        lines: [line(res(outEdge.name), pl(' = '), up(dataIn.name), pl(' + '), loc(bIn.name)), ...scalarSuffix],
      }
    }
    case 'activation': {
      const act = ACTIVATIONS[op.meta!.activation!]
      const inEdge = ir.edges.get(op.inputs[0])!
      return {
        title: `Forward: ${act.symbol} — ${outEdge.id === 'Yhat' ? 'output' : `layer ${l}`}`,
        lines: [
          line(res(outEdge.name), pl(' = '), loc(`${act.symbol}(${inEdge.name})`), pl(', elementwise')),
          ...scalarSuffix,
        ],
      }
    }
    case 'loss':
      return explainLossForward(ir, trace)
    default:
      return { title: opId, lines: [] }
  }
}
