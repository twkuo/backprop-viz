import type { GraphIR } from '../engine/graphIR'
import { ACTIVATIONS } from '../engine/activations'
import { linePath } from '../layout/geometry'
import { finalizeGraph, type Anchor, type Pt, type VisEdge, type VisGraph, type VisNode } from './visTypes'

const STEPW = 200
const MARGIN = 70
const Y_X = 70 // input row
const Y_MM = 132 // matmul row
const Y_ADD = 196
const Y_BIAS = 252
const Y_ACT = 310 // hidden-state (h) spine
const DX = 38 // matmul half-offset within a column
const MATMUL: [number, number] = [64, 32]
const OP: [number, number] = [76, 34]
const STUB = 22
const SRC = 28
const HEAD_DX = 96 // output-head horizontal spacing

/** Boundary point of a node's box on the line toward `toward`. */
function port(n: VisNode, toward: Pt): Pt {
  const dx = toward.x - n.x
  const dy = toward.y - n.y
  if (dx === 0 && dy === 0) return { x: n.x, y: n.y }
  const s = 1 / Math.max(Math.abs(dx) / (n.w / 2), Math.abs(dy) / (n.h / 2))
  return { x: n.x + dx * s, y: n.y + dy * s }
}

/**
 * Unrolled vanilla RNN: one column per time step (mxh/mhh → + → +b_h → tanh),
 * the recurrent state hₜ₋₁ carried right into the next step's mhh, and the
 * shared weights W_xh/W_hh/b_h repeated (faintly) at every step.
 */
export function buildRnnVis(ir: GraphIR): VisGraph {
  const T = ir.seqLen!
  const actLabel = ACTIVATIONS[ir.nodes.get('act@1')!.meta!.activation!].symbol
  const nodes: VisNode[] = []
  const stepX = (t: number) => MARGIN + (t - 1) * STEPW
  const headX = MARGIN + T * STEPW

  const add = (n: VisNode) => {
    nodes.push(n)
    return n
  }
  const opNode = (id: string, label: string, x: number, y: number, size = OP): VisNode =>
    add({ id, kind: 'op', shape: 'rect', label, x, y, w: size[0], h: size[1], irOpIds: [id] })
  const stub = (
    id: string,
    label: string,
    x: number,
    y: number,
    shape: VisNode['shape'],
    role: VisNode['role'],
    size = STUB,
  ): VisNode =>
    add({ id, kind: 'stub', shape, label, x, y, w: size, h: size, irOpIds: [id], role })

  // h₀ zero-state, left of column 1
  stub('src:h0', 'h₀', stepX(1) - 96, Y_ACT, 'circle', 'data', SRC)

  for (let t = 1; t <= T; t++) {
    const x = stepX(t)
    stub(`src:x@${t}`, `x${sub(t)}`, x - DX, Y_X, 'circle', 'data', SRC)
    stub(`src:Wxh@${t}`, 'Wxh', x - DX - 50, Y_MM, 'square', 'param')
    stub(`src:Whh@${t}`, 'Whh', x + DX + 50, Y_MM, 'square', 'param')
    stub(`src:bh@${t}`, 'bh', x + 52, Y_BIAS, 'square', 'param')
    opNode(`mxh@${t}`, '×', x - DX, Y_MM, MATMUL)
    opNode(`mhh@${t}`, '×', x + DX, Y_MM, MATMUL)
    opNode(`add@${t}`, '+', x, Y_ADD)
    opNode(`bias@${t}`, '+ bₕ', x, Y_BIAS)
    opNode(`act@${t}`, actLabel, x, Y_ACT)
  }

  // output head along the h spine, right of the last step
  opNode('mhy', '×', headX, Y_ACT)
  stub('src:W_hy', 'Why', headX, Y_ACT + 56, 'square', 'param')
  const hasOutAct = Boolean(ir.nodes.get('acto'))
  opNode('biaso', '+ b_y', headX + HEAD_DX, Y_ACT)
  stub('src:b_y', 'by', headX + HEAD_DX, Y_ACT + 56, 'square', 'param')
  let lossX = headX + 2 * HEAD_DX
  if (hasOutAct) {
    opNode('acto', 'σ', headX + 2 * HEAD_DX, Y_ACT)
    lossX = headX + 3 * HEAD_DX
  }
  add({
    id: 'loss',
    kind: 'op',
    shape: 'rect',
    label: ir.config.loss === 'mse' ? 'MSE' : 'BCE',
    x: lossX,
    y: Y_ACT,
    w: OP[0],
    h: OP[1],
    irOpIds: ['loss'],
  })
  stub('src:Y', 'y', lossX, Y_ACT + 56, 'circle', 'target', SRC)
  stub('sink:L', 'L', lossX + HEAD_DX, Y_ACT, 'circle', 'loss', 34)

  const byId = new Map(nodes.map((n) => [n.id, n]))

  // edges: one vis edge per IR edge (timeline references every edge)
  const edges: VisEdge[] = []
  for (const e of ir.edges.values()) {
    const from = byId.get(e.from)
    const to = byId.get(e.to)
    if (!from || !to) continue
    const p0 = port(from, { x: to.x, y: to.y })
    const p1 = port(to, { x: from.x, y: from.y })
    const mid: Pt = { x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2 }
    const steep = Math.abs(p1.y - p0.y) > Math.abs(p1.x - p0.x)
    const valueAnchor: Anchor = steep
      ? { x: mid.x - 8, y: mid.y, place: 'left' }
      : { x: mid.x, y: mid.y - 7, place: 'above' }
    const gradAnchor: Anchor | undefined =
      e.role === 'target'
        ? undefined
        : steep
          ? { x: mid.x + 8, y: mid.y, place: 'right' }
          : { x: mid.x, y: mid.y + 7, place: 'below' }
    // keep the canvas readable: hide param + internal-merge chips until hover/animation
    const declutterable =
      e.role === 'param' || /^(oxh|ohh|s|z)@/.test(e.id) || e.id === 'ohy' || e.id === 'zo'
    edges.push({
      id: e.id,
      irEdgeId: e.id,
      from: e.from,
      to: e.to,
      role: e.role,
      name: e.name,
      d: linePath(p0, p1),
      valueAnchor,
      gradAnchor,
      gradMode: 'full',
      layer: e.layer,
      declutterable,
    })
  }

  const headers: { label: string; x: number }[] = []
  for (let t = 1; t <= T; t++) headers.push({ label: `t = ${t}`, x: stepX(t) })
  headers.push({ label: 'output', x: headX + HEAD_DX / 2 })

  const width = lossX + 2 * HEAD_DX
  const height = Y_ACT + 110
  return finalizeGraph('layer', nodes, edges, width, height, true, headers)
}

const SUBS = '₀₁₂₃₄₅₆₇₈₉'
function sub(n: number): string {
  return String(n)
    .split('')
    .map((d) => SUBS[Number(d)] ?? d)
    .join('')
}
