import type { GraphIR, NetworkConfig } from '../engine/graphIR'
import { layerOutputEdge, layerPreActEdge, numLayers } from '../engine/graphIR'
import { ACTIVATIONS } from '../engine/activations'
import { toSub } from '../engine/format'
import { circlePort, dir, lerpPt, linePath, normalUp, offset } from '../layout/geometry'
import { finalizeGraph, type Anchor, type Pt, type VisEdge, type VisGraph, type VisNode } from './visTypes'

const VGAP = 112
const SRC_TO_JCT = 42
const SRC_TO_SUM = 215 // source column → Σ column
const SUM_TO_ACT = 86
const ACT_TO_LOSS = 150
const LOSS_TO_SINK = 112
const NODE_R = 22
const STUB = 22
const FAN_R = 74

export const NEURON_MAX_HIDDEN_LAYERS = 3
export const NEURON_MAX_WIDTH = 5

export function neuronViewAllowed(config: NetworkConfig): boolean {
  return (
    config.hidden.length <= NEURON_MAX_HIDDEN_LAYERS &&
    config.hidden.every((n) => n <= NEURON_MAX_WIDTH)
  )
}

/**
 * Neuron view: per-neuron Σ (fused matmul+bias) and σ vertices. Every weight,
 * bias and activation is its own scalar edge. Fan-out goes through a small
 * junction dot — the "copy" vertex where backward gradients add up.
 */
export function buildNeuronVis(ir: GraphIR): VisGraph {
  const nodes: VisNode[] = []
  const edges: VisEdge[] = []
  const headers: { label: string; x: number }[] = []
  const L = numLayers(ir)
  const sizes = ir.layerSizes
  const maxN = Math.max(...sizes)
  const topY = 92
  const centerY = topY + ((maxN - 1) * VGAP) / 2
  const rowY = (n: number, j: number) => centerY + (j - (n - 1) / 2) * VGAP

  const addNode = (n: VisNode) => {
    nodes.push(n)
    return n
  }

  // ---- node columns -------------------------------------------------------
  let cursorX = 80
  const srcNodes: VisNode[][] = [] // per layer 0..L: the nodes producing a^l
  srcNodes[0] = []
  for (let i = 0; i < sizes[0]; i++) {
    srcNodes[0].push(
      addNode({
        id: `in:${i}`,
        kind: 'stub',
        shape: 'circle',
        label: `x${toSub(i + 1)}`,
        x: cursorX,
        y: rowY(sizes[0], i),
        w: 32,
        h: 32,
        irOpIds: ['src:X'],
        role: 'data',
      }),
    )
  }
  headers.push({ label: 'Input', x: cursorX })

  const sumNodes: VisNode[][] = [] // 1-based by layer
  for (let l = 1; l <= L; l++) {
    const n = sizes[l]
    const hasAct = Boolean(ir.nodes.get(`act${l}`))
    const sumX = cursorX + SRC_TO_SUM
    sumNodes[l] = []
    srcNodes[l] = []
    for (let j = 0; j < n; j++) {
      const y = rowY(n, j)
      const sum = addNode({
        id: `sum:${l}:${j}`,
        kind: 'op',
        shape: 'circle',
        label: 'Σ',
        x: sumX,
        y,
        w: NODE_R * 2,
        h: NODE_R * 2,
        irOpIds: [`matmul${l}`, `bias${l}`],
        neuron: { layer: l, index: j },
      })
      if (hasAct) {
        const act = addNode({
          id: `act:${l}:${j}`,
          kind: 'op',
          shape: 'circle',
          label: ACTIVATIONS[ir.nodes.get(`act${l}`)!.meta!.activation!].symbol,
          x: sumX + SUM_TO_ACT,
          y,
          w: NODE_R * 2,
          h: NODE_R * 2,
          irOpIds: [`act${l}`],
          neuron: { layer: l, index: j },
        })
        srcNodes[l].push(act)
      } else {
        srcNodes[l].push(sum)
      }
      sumNodes[l].push(sum)
    }
    const colCenter = hasAct ? sumX + SUM_TO_ACT / 2 : sumX
    headers.push({ label: l === L ? 'Output' : `Hidden ${l}`, x: colCenter })
    cursorX = hasAct ? sumX + SUM_TO_ACT : sumX
  }

  const lossX = cursorX + ACT_TO_LOSS
  const lossNode = addNode({
    id: 'loss',
    kind: 'op',
    shape: 'rect',
    label: ir.config.loss === 'mse' ? 'MSE' : 'BCE',
    x: lossX,
    y: centerY,
    w: 78,
    h: 42,
    irOpIds: ['loss'],
  })
  headers.push({ label: 'Loss', x: lossX })
  const yStub = addNode({
    id: 'src:Y',
    kind: 'stub',
    shape: 'circle',
    label: 'y',
    x: lossX,
    y: centerY + 108,
    w: 30,
    h: 30,
    irOpIds: ['src:Y'],
    role: 'target',
  })
  const sinkNode = addNode({
    id: 'sink:L',
    kind: 'stub',
    shape: 'circle',
    label: 'L',
    x: lossX + LOSS_TO_SINK,
    y: centerY,
    w: 36,
    h: 36,
    irOpIds: ['sink:L'],
    role: 'loss',
  })

  // ---- edges ---------------------------------------------------------------
  const irEdge = (id: string) => ir.edges.get(id)!

  const aboveMid = (p0: Pt, p1: Pt): Anchor => ({
    ...lerpPt(p0, p1, 0.5),
    y: (p0.y + p1.y) / 2 - 6,
    place: 'above',
  })
  const belowMid = (p0: Pt, p1: Pt): Anchor => ({
    ...lerpPt(p0, p1, 0.5),
    y: (p0.y + p1.y) / 2 + 6,
    place: 'below',
  })

  // data fans, layer by layer
  for (let l = 1; l <= L; l++) {
    const nIn = sizes[l - 1]
    const nOut = sizes[l]
    const srcEdgeId = layerOutputEdge(ir, l - 1)
    const layerOf = irEdge(srcEdgeId).layer
    for (let i = 0; i < nIn; i++) {
      const src = srcNodes[l - 1][i]
      const srcPort = { x: src.x + src.w / 2, y: src.y }
      if (nOut > 1) {
        const jct = addNode({
          id: `jct:${l - 1}:${i}`,
          kind: 'junction',
          shape: 'dot',
          label: '',
          x: src.x + src.w / 2 + SRC_TO_JCT,
          y: src.y,
          w: 7,
          h: 7,
          irOpIds: [],
        })
        const jPt = { x: jct.x, y: jct.y }
        edges.push({
          id: `${srcEdgeId}@${i},0`,
          irEdgeId: srcEdgeId,
          cell: [i, 0],
          from: src.id,
          to: jct.id,
          role: 'data',
          name: l === 1 ? `x${toSub(i + 1)}` : `a${toSub(i + 1)}`,
          d: linePath(srcPort, { x: jPt.x - 4, y: jPt.y }),
          valueAnchor: aboveMid(srcPort, jPt),
          gradAnchor: belowMid(srcPort, jPt),
          gradMode: 'full',
          layer: layerOf,
          declutterable: false,
        })
        for (let j = 0; j < nOut; j++) {
          const sum = sumNodes[l][j]
          const p0 = offset(jPt, dir(jPt, sum), 5)
          const p1 = circlePort(sum, jPt, NODE_R)
          const t = [0.34, 0.52, 0.7][(i + j) % 3]
          const tan = dir(p0, p1)
          const anchorPt = offset(lerpPt(p0, p1, t), normalUp(tan), 9)
          edges.push({
            id: `${srcEdgeId}@${i},0->${j}`,
            irEdgeId: srcEdgeId,
            cell: [i, 0],
            from: jct.id,
            to: sum.id,
            role: 'data',
            name: l === 1 ? `x${toSub(i + 1)}` : `a${toSub(i + 1)}`,
            d: linePath(p0, p1),
            gradAnchor: { ...anchorPt, place: 'above' },
            gradMode: 'contribution',
            branchTo: j,
            layer: layerOf,
            declutterable: true,
          })
        }
      } else {
        const sum = sumNodes[l][0]
        const p1 = circlePort(sum, srcPort, NODE_R)
        edges.push({
          id: `${srcEdgeId}@${i},0`,
          irEdgeId: srcEdgeId,
          cell: [i, 0],
          from: src.id,
          to: sum.id,
          role: 'data',
          name: l === 1 ? `x${toSub(i + 1)}` : `a${toSub(i + 1)}`,
          d: linePath(srcPort, p1),
          valueAnchor: aboveMid(srcPort, p1),
          gradAnchor: belowMid(srcPort, p1),
          gradMode: 'full',
          branchTo: 0,
          layer: layerOf,
          declutterable: false,
        })
      }
    }

    // parameter fans on a lower-left arc around each Σ
    const declutterable = (nIn + 1) * nOut > 12
    for (let j = 0; j < nOut; j++) {
      const sum = sumNodes[l][j]
      const k = nIn + 1
      const theta = (m: number) => {
        const start = 168
        const end = 97
        const deg = k === 1 ? end : start - (m * (start - end)) / (k - 1)
        return (deg * Math.PI) / 180
      }
      for (let m = 0; m < k; m++) {
        const isBias = m === k - 1
        const ang = theta(m)
        const S = { x: sum.x + FAN_R * Math.cos(ang), y: sum.y + FAN_R * Math.sin(ang) }
        const stubId = isBias ? `stub:b${l}:${j}` : `stub:W${l}:${j}:${m}`
        addNode({
          id: stubId,
          kind: 'stub',
          shape: 'square',
          label: '',
          x: S.x,
          y: S.y,
          w: STUB,
          h: STUB,
          irOpIds: [isBias ? `src:b${l}` : `src:W${l}`],
          role: 'param',
          neuron: { layer: l, index: j },
        })
        const toSum = dir(S, sum)
        const p0 = offset(S, toSum, 13)
        const p1 = circlePort(sum, S, NODE_R)
        const mostlyBelow = Math.sin(ang) > 0.88
        const chipAnchor: Anchor = {
          ...offset(S, toSum, -14),
          place: mostlyBelow ? 'below' : 'left',
        }
        edges.push({
          id: isBias ? `b${l}@${j},0` : `W${l}@${j},${m}`,
          irEdgeId: isBias ? `b${l}` : `W${l}`,
          cell: isBias ? [j, 0] : [j, m],
          from: stubId,
          to: sum.id,
          role: 'param',
          name: isBias ? `b${toSub(j + 1)}` : `w${toSub(j + 1)}${toSub(m + 1)}`,
          d: linePath(p0, p1),
          valueAnchor: chipAnchor,
          gradMode: 'full',
          branchTo: j,
          layer: l,
          declutterable,
        })
      }
    }

    // z edges Σ→σ (when the layer has an activation)
    const hasAct = Boolean(ir.nodes.get(`act${l}`))
    if (hasAct) {
      const preActEdge = layerPreActEdge(ir, l)
      for (let j = 0; j < nOut; j++) {
        const sum = sumNodes[l][j]
        const act = srcNodes[l][j]
        const p0 = { x: sum.x + NODE_R, y: sum.y }
        const p1 = { x: act.x - NODE_R, y: act.y }
        edges.push({
          id: `${preActEdge}@${j},0`,
          irEdgeId: preActEdge,
          cell: [j, 0],
          from: sum.id,
          to: act.id,
          role: 'data',
          name: `z${toSub(j + 1)}`,
          d: linePath(p0, p1),
          valueAnchor: aboveMid(p0, p1),
          gradAnchor: belowMid(p0, p1),
          gradMode: 'full',
          layer: l,
          declutterable: false,
        })
      }
    }
  }

  // ŷ → loss
  const outNode = srcNodes[L][0]
  {
    const p0 = { x: outNode.x + outNode.w / 2, y: outNode.y }
    const p1 = { x: lossNode.x - lossNode.w / 2, y: lossNode.y }
    edges.push({
      id: 'Yhat@0,0',
      irEdgeId: 'Yhat',
      cell: [0, 0],
      from: outNode.id,
      to: 'loss',
      role: 'data',
      name: 'ŷ',
      d: linePath(p0, p1),
      valueAnchor: aboveMid(p0, p1),
      gradAnchor: belowMid(p0, p1),
      gradMode: 'full',
      layer: irEdge('Yhat').layer,
      declutterable: false,
    })
  }
  // y → loss (no gradient)
  {
    const p0 = { x: yStub.x, y: yStub.y - yStub.h / 2 }
    const p1 = { x: lossNode.x, y: lossNode.y + lossNode.h / 2 }
    edges.push({
      id: 'Y@0,0',
      irEdgeId: 'Y',
      cell: [0, 0],
      from: 'src:Y',
      to: 'loss',
      role: 'target',
      name: 'y',
      d: linePath(p0, p1),
      valueAnchor: { x: p0.x - 8, y: (p0.y + p1.y) / 2, place: 'left' },
      gradMode: 'full',
      layer: irEdge('Y').layer,
      declutterable: false,
    })
  }
  // L → sink
  {
    const p0 = { x: lossNode.x + lossNode.w / 2, y: lossNode.y }
    const p1 = { x: sinkNode.x - sinkNode.w / 2, y: sinkNode.y }
    edges.push({
      id: 'L@0,0',
      irEdgeId: 'L',
      cell: [0, 0],
      from: 'loss',
      to: 'sink:L',
      role: 'loss',
      name: 'L',
      d: linePath(p0, p1),
      valueAnchor: aboveMid(p0, p1),
      gradAnchor: belowMid(p0, p1),
      gradMode: 'full',
      layer: irEdge('L').layer,
      declutterable: false,
    })
  }

  const declutter = sizes.some(
    (n, idx) => idx > 0 && (sizes[idx - 1] + 1) * n > 12,
  )
  const width = sinkNode.x + 90
  const height = topY + (maxN - 1) * VGAP + 200
  return finalizeGraph('neuron', nodes, edges, width, height, declutter, headers)
}
