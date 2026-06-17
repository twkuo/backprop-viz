import type { GraphIR } from '../engine/graphIR'
import { ACTIVATIONS } from '../engine/activations'
import { toSup } from '../engine/format'
import { linePath } from '../layout/geometry'
import { finalizeGraph, type VisEdge, type VisGraph, type VisNode } from './visTypes'

const COLW = 168
const MARGIN_X = 70
const MAIN_Y = 150
const STUB_DY = 128
const OP_W = 92
const OP_H = 46
const STUB_SIZE = 32

/**
 * Layer view: the IR rendered 1:1. One column per op vertex along a horizontal
 * chain; parameter sources hang below their consumer as square stubs.
 */
export function buildLayerVis(ir: GraphIR): VisGraph {
  const nodes: VisNode[] = []
  const edges: VisEdge[] = []

  const colX = (i: number) => MARGIN_X + i * COLW
  const stubY = MAIN_Y + STUB_DY

  // main chain: src:X, ops…, sink:L
  nodes.push({
    id: 'src:X',
    kind: 'stub',
    shape: 'circle',
    label: 'x',
    x: colX(0),
    y: MAIN_Y,
    w: 34,
    h: 34,
    irOpIds: ['src:X'],
    role: 'data',
  })

  ir.topoOrder.forEach((opId, i) => {
    const op = ir.nodes.get(opId)!
    let label = ''
    switch (op.kind) {
      case 'matmul':
        label = 'MatMul'
        break
      case 'addbias':
        label = `+ b${toSup(op.layer)}`
        break
      case 'activation':
        label = ACTIVATIONS[op.meta!.activation!].symbol
        break
      case 'loss':
        label = op.meta!.loss === 'mse' ? 'MSE' : 'BCE'
        break
    }
    nodes.push({
      id: opId,
      kind: 'op',
      shape: 'rect',
      label,
      x: colX(i + 1),
      y: MAIN_Y,
      w: OP_W,
      h: OP_H,
      irOpIds: [opId],
    })
  })

  const sinkCol = ir.topoOrder.length + 1
  nodes.push({
    id: 'sink:L',
    kind: 'stub',
    shape: 'circle',
    label: 'L',
    x: colX(sinkCol),
    y: MAIN_Y,
    w: 38,
    h: 38,
    irOpIds: ['sink:L'],
    role: 'loss',
  })

  // parameter / target stubs below their consumer
  for (const edge of ir.edges.values()) {
    if (edge.role !== 'param' && edge.role !== 'target') continue
    const consumer = nodes.find((n) => n.id === edge.to)!
    nodes.push({
      id: edge.from,
      kind: 'stub',
      shape: edge.role === 'param' ? 'square' : 'circle',
      label: edge.name,
      x: consumer.x,
      y: stubY,
      w: STUB_SIZE,
      h: STUB_SIZE,
      irOpIds: [edge.from],
      role: edge.role,
    })
  }

  const byId = new Map(nodes.map((n) => [n.id, n]))

  // edges
  for (const e of ir.edges.values()) {
    const from = byId.get(e.from)!
    const to = byId.get(e.to)!
    const vertical = e.role === 'param' || e.role === 'target'
    let d: string
    let mid: { x: number; y: number }
    if (vertical) {
      const p0 = { x: from.x, y: from.y - from.h / 2 }
      const p1 = { x: to.x, y: to.y + to.h / 2 }
      d = linePath(p0, p1)
      mid = { x: p0.x, y: (p0.y + p1.y) / 2 }
    } else {
      const p0 = { x: from.x + from.w / 2, y: from.y }
      const p1 = { x: to.x - to.w / 2, y: to.y }
      d = linePath(p0, p1)
      mid = { x: (p0.x + p1.x) / 2, y: p0.y }
    }
    edges.push({
      id: e.id,
      irEdgeId: e.id,
      from: e.from,
      to: e.to,
      role: e.role,
      name: e.name,
      d,
      valueAnchor: vertical
        ? { x: mid.x - 8, y: mid.y, place: 'left' }
        : { x: mid.x, y: mid.y - 7, place: 'above' },
      gradAnchor:
        e.role === 'target'
          ? undefined // no gradient w.r.t. the target y
          : vertical
            ? { x: mid.x + 8, y: mid.y, place: 'right' }
            : { x: mid.x, y: mid.y + 7, place: 'below' },
      gradMode: 'full',
      layer: e.layer,
      declutterable: false,
    })
  }

  const width = colX(sinkCol) + MARGIN_X
  const height = stubY + 80
  return finalizeGraph('layer', nodes, edges, width, height, false, [])
}
