import type { EdgeRole } from '../engine/graphIR'

export type ViewKind = 'layer' | 'neuron'

export interface Pt {
  x: number
  y: number
}

/** Chip anchor: a point on/near the edge plus which side the chip sits on. */
export interface Anchor extends Pt {
  place: 'above' | 'below' | 'left' | 'right'
}

export interface VisNode {
  id: string
  kind: 'op' | 'stub' | 'junction'
  shape: 'circle' | 'rect' | 'square' | 'dot'
  /** Main label drawn inside the node ('' for junction dots). */
  label: string
  x: number
  y: number
  /** Bounding size: rects use w×h, circles use w as diameter. */
  w: number
  h: number
  /** IR op ids this vertex maps to (neuron Σ fuses matmul+bias). */
  irOpIds: string[]
  /** Role coloring for stubs. */
  role?: EdgeRole
  neuron?: { layer: number; index: number }
}

export interface VisEdge {
  id: string
  irEdgeId: string
  /** Present in neuron view: which tensor cell this scalar edge reads. */
  cell?: [row: number, col: number]
  from: string
  to: string
  role: EdgeRole
  /** Display name for chips, e.g. 'W¹', 'a₂', 'w₂₁'. */
  name: string
  /** SVG path data (forward direction: from → to). */
  d: string
  /** Anchor for the value chip; undefined → edge shows no value chip. */
  valueAnchor?: Anchor
  /** Anchor for the gradient chip; undefined → edge never shows a gradient. */
  gradAnchor?: Anchor
  /**
   * 'full': chip shows ∂L/∂(var) (accumulated total for fan-out variables).
   * 'contribution': chip shows one branch's share w·δ flowing along this edge.
   */
  gradMode: 'full' | 'contribution'
  /** For neuron-view branch edges: index of the consuming neuron. */
  branchTo?: number
  /** 1-based weight layer this edge belongs to (0 = input side). */
  layer: number
  /** Hidden under the declutter rule unless hovered/animated/recent. */
  declutterable: boolean
}

export interface VisGraph {
  view: ViewKind
  nodes: VisNode[]
  edges: VisEdge[]
  width: number
  height: number
  declutter: boolean
  nodeById: Map<string, VisNode>
  edgeById: Map<string, VisEdge>
  /** Column headers drawn above the graph: label + x position. */
  headers: { label: string; x: number }[]
}

export function finalizeGraph(
  view: ViewKind,
  nodes: VisNode[],
  edges: VisEdge[],
  width: number,
  height: number,
  declutter: boolean,
  headers: { label: string; x: number }[],
): VisGraph {
  return {
    view,
    nodes,
    edges,
    width,
    height,
    declutter,
    nodeById: new Map(nodes.map((n) => [n.id, n])),
    edgeById: new Map(edges.map((e) => [e.id, e])),
    headers,
  }
}
