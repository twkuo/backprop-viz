import { useAppStore } from '../state/store'
import { formatNum } from '../engine/format'
import { get, type Tensor } from '../engine/tensor'
import type { Trace } from '../engine/trace'
import type { VisEdge, VisNode } from '../graph/visTypes'
import { edgeProvenance, nodeCard } from '../graph/inspect'
import { FormulaLines } from './FormulaLines'

function MatrixTable({ t }: { t: Tensor }) {
  const [rows, cols] = t.shape
  if (rows > 10 || cols > 10) {
    return (
      <div className="hint">
        [{rows}×{cols}] — too large to list
      </div>
    )
  }
  return (
    <table className="mat">
      <tbody>
        {Array.from({ length: rows }, (_, r) => (
          <tr key={r}>
            {Array.from({ length: cols }, (_, c) => (
              <td key={c}>{formatNum(get(t, r, c))}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  )
}

const ROLE_LABEL: Record<string, string> = {
  data: 'data (activation)',
  param: 'trainable parameter',
  target: 'training target',
  loss: 'loss',
}

export function Inspector() {
  const hover = useAppStore((s) => s.hover)
  const pinned = useAppStore((s) => s.pinned)
  const visGraph = useAppStore((s) => s.visGraph)
  const trace = useAppStore((s) => s.trace)

  const id = hover ?? pinned
  const edge = id ? visGraph.edgeById.get(id) : undefined
  const node = id && !edge ? visGraph.nodeById.get(id) : undefined

  return (
    <div className="card">
      <h3>Inspector {pinned ? '· pinned' : ''}</h3>
      {!edge && !node && (
        <div className="hint">
          Hover or click any edge (variable) or vertex (function) to see where it comes from, what
          it feeds into, and the formula behind it. Click to pin.
        </div>
      )}
      {edge && <EdgeCard edge={edge} trace={trace} />}
      {node && <NodeCardView node={node} />}
    </div>
  )
}

function EdgeCard({ edge, trace }: { edge: VisEdge; trace: Trace }) {
  const visGraph = useAppStore((s) => s.visGraph)
  const ir = useAppStore((s) => s.ir)
  const isNeuron = visGraph.view === 'neuron'

  const value = trace.values.get(edge.irEdgeId)
  const grad = trace.grads.get(edge.irEdgeId)
  const cell = isNeuron ? edge.cell : undefined
  const scalarCell = cell ?? (value && value.data.length === 1 ? ([0, 0] as const) : undefined)
  const prov = edgeProvenance(ir, trace, visGraph, edge)

  return (
    <>
      <div className="inspector-name">{edge.name}</div>
      <div className="inspector-sub">
        {ROLE_LABEL[edge.role] ?? edge.role}
        {value ? ` · shape ${value.shape[0]}×${value.shape[1]}` : ''}
        {cell && value && value.data.length > 1 ? ` · entry [${cell[0] + 1}, ${cell[1] + 1}]` : ''}
      </div>

      <div className="insp-row">
        <span className="mat-label value">value</span>
        {scalarCell ? (
          <span className="insp-num">{formatNum(get(value!, scalarCell[0], scalarCell[1]))}</span>
        ) : null}
      </div>
      {!scalarCell && value && <MatrixTable t={value} />}

      {grad && edge.role !== 'target' && (
        <>
          <div className="insp-row">
            <span className="mat-label grad">∂L/∂{edge.name}</span>
            {scalarCell ? (
              <span className="insp-num">{formatNum(get(grad, scalarCell[0], scalarCell[1]))}</span>
            ) : null}
          </div>
          {!scalarCell && <MatrixTable t={grad} />}
        </>
      )}

      <div className="insp-section">
        <div className="insp-h">Where it comes from</div>
        <div className="insp-text">{prov.producedBy}</div>
        <FormulaLines lines={prov.formulaLines} />
      </div>
      <div className="insp-section">
        <div className="insp-h">Where it goes</div>
        {prov.usedBy.map((u, i) => (
          <div key={i} className="insp-text">
            {u}
          </div>
        ))}
      </div>
    </>
  )
}

function NodeCardView({ node }: { node: VisNode }) {
  const visGraph = useAppStore((s) => s.visGraph)
  const ir = useAppStore((s) => s.ir)
  const trace = useAppStore((s) => s.trace)

  const card = nodeCard(ir, trace, visGraph, node)
  if (!card) {
    // stubs & junctions
    return (
      <>
        <div className="inspector-name">{node.label || 'fork'}</div>
        <div className="inspector-sub">
          {node.kind === 'junction'
            ? 'Fan-out point: the value is copied to several consumers — on the way back, their gradients ADD here.'
            : node.role === 'param'
              ? 'Source of a trainable parameter. Updated by every SGD step.'
              : node.role === 'target'
                ? 'Training target from the current sample.'
                : node.role === 'loss'
                  ? 'The final loss value — backprop starts here with ∂L/∂L = 1.'
                  : 'Input from the current training sample.'}
        </div>
      </>
    )
  }
  return (
    <>
      <div className="inspector-name">{card.title}</div>
      <div className="inspector-sub">{card.kindText}</div>
      <div className="insp-section">
        <div className="insp-h">Inputs</div>
        <div className="insp-list">
          {card.inputs.map((t, i) => (
            <div key={i}>{t}</div>
          ))}
        </div>
      </div>
      {card.output && (
        <div className="insp-section">
          <div className="insp-h">Output</div>
          <div className="insp-list">{card.output}</div>
        </div>
      )}
      <div className="insp-section">
        <div className="insp-h">Formula</div>
        <FormulaLines lines={card.formulaLines} />
      </div>
      {card.backwardRule && <div className="insp-back">{card.backwardRule}</div>}
    </>
  )
}
