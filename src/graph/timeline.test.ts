import { describe, expect, it } from 'vitest'
import { buildGraphIR, type NetworkConfig } from '../engine/graphIR'
import { initNetwork } from '../engine/network'
import { computeTrace } from '../engine/trace'
import { get } from '../engine/tensor'
import { buildLayerVis } from './buildLayerVis'
import { buildNeuronVis } from './buildNeuronVis'
import { buildTimeline } from './timeline'

const CONFIGS: NetworkConfig[] = [
  {
    inputSize: 1,
    hidden: [1],
    outputSize: 1,
    activation: 'sigmoid',
    outputActivation: 'linear',
    loss: 'mse',
    seed: 7,
  },
  {
    inputSize: 2,
    hidden: [3],
    outputSize: 1,
    activation: 'tanh',
    outputActivation: 'sigmoid',
    loss: 'bce',
    seed: 11,
  },
  {
    inputSize: 2,
    hidden: [4, 3],
    outputSize: 1,
    activation: 'relu',
    outputActivation: 'linear',
    loss: 'mse',
    seed: 3,
  },
]

function makeCase(config: NetworkConfig) {
  const ir = buildGraphIR(config)
  const net = initNetwork(ir)
  const sample = {
    x: Array.from({ length: config.inputSize }, (_, i) => 0.4 + 0.3 * i),
    y: [config.loss === 'bce' ? 1 : 0.5],
  }
  const trace = computeTrace(ir, net, sample)
  return { ir, net, trace }
}

describe.each(CONFIGS.map((c) => [c.hidden.join('-') || 'none', c] as const))(
  'timeline invariants (hidden=%s)',
  (_name, config) => {
    const { ir, trace } = makeCase(config)

    it('layer view: every step references existing vis elements', () => {
      const vis = buildLayerVis(ir)
      for (const mode of ['forward', 'backward', 'full'] as const) {
        for (const step of buildTimeline(ir, trace, 'layer', mode)) {
          if (step.focusNodeId) expect(vis.nodeById.has(step.focusNodeId), step.focusNodeId).toBe(true)
          for (const p of step.pulses) expect(vis.edgeById.has(p.visEdgeId), p.visEdgeId).toBe(true)
          for (const r of step.reveals) expect(vis.edgeById.has(r.visEdgeId), r.visEdgeId).toBe(true)
        }
      }
    })

    it('layer view: backward reveals every gradient exactly once, after its upstream', () => {
      const steps = buildTimeline(ir, trace, 'layer', 'backward')
      const revealed = new Set<string>()
      for (const ev of trace.events) {
        const step = steps[trace.events.indexOf(ev)]
        if (ev.kind !== 'seed') {
          expect(revealed.has(ev.upstreamEdgeId), `${ev.kind} upstream ${ev.upstreamEdgeId}`).toBe(true)
        }
        for (const r of step.reveals) {
          expect(revealed.has(r.visEdgeId)).toBe(false)
          revealed.add(r.visEdgeId)
        }
      }
      for (const edge of ir.edges.values()) {
        if (edge.role === 'target') continue
        expect(revealed.has(edge.id), edge.id).toBe(true)
      }
    })

    it('neuron view: every step references existing vis elements', () => {
      const vis = buildNeuronVis(ir)
      for (const mode of ['forward', 'backward', 'full'] as const) {
        for (const step of buildTimeline(ir, trace, 'neuron', mode)) {
          if (step.focusNodeId) expect(vis.nodeById.has(step.focusNodeId), step.focusNodeId).toBe(true)
          for (const p of step.pulses) expect(vis.edgeById.has(p.visEdgeId), p.visEdgeId).toBe(true)
          for (const r of step.reveals) expect(vis.edgeById.has(r.visEdgeId), r.visEdgeId).toBe(true)
        }
      }
    })

    it('neuron view: accumulated partials equal the tensor gradients', () => {
      const steps = buildTimeline(ir, trace, 'neuron', 'backward')
      const finals = new Map<string, number>()
      for (const step of steps) {
        for (const r of step.reveals) {
          if (r.partial?.isFinal) finals.set(r.visEdgeId, r.partial.runningTotal)
        }
      }
      const vis = buildNeuronVis(ir)
      for (const [visEdgeId, total] of finals) {
        const edge = vis.edgeById.get(visEdgeId)!
        const g = trace.grads.get(edge.irEdgeId)!
        expect(total).toBeCloseTo(get(g, edge.cell![0], edge.cell![1]), 10)
      }
      expect(finals.size).toBeGreaterThan(0)
    })

    it('neuron view: every scalar grad chip receives a final reveal', () => {
      const vis = buildNeuronVis(ir)
      const steps = buildTimeline(ir, trace, 'neuron', 'backward')
      const finalRevealed = new Set<string>()
      for (const step of steps) {
        for (const r of step.reveals) {
          if (r.kind !== 'grad') continue
          if (!r.partial || r.partial.isFinal) finalRevealed.add(r.visEdgeId)
        }
      }
      for (const edge of vis.edges) {
        if (!edge.gradAnchor && edge.gradMode !== 'full') continue
        if (edge.role === 'target') continue
        if (edge.gradMode === 'contribution') continue
        expect(finalRevealed.has(edge.id), edge.id).toBe(true)
      }
    })

    it('neuron view: scalar cell reads agree with tensors', () => {
      const vis = buildNeuronVis(ir)
      for (const edge of vis.edges) {
        const v = trace.values.get(edge.irEdgeId)
        expect(v, edge.irEdgeId).toBeTruthy()
        const [r, c] = edge.cell!
        expect(r).toBeLessThan(v!.shape[0])
        expect(c).toBeLessThan(v!.shape[1])
      }
    })
  },
)

describe('forward timeline reveals every computed value', () => {
  const { ir, trace } = makeCase(CONFIGS[1])

  it('layer view', () => {
    const steps = buildTimeline(ir, trace, 'layer', 'forward')
    const revealed = new Set(steps.flatMap((s) => s.reveals.map((r) => r.visEdgeId)))
    for (const edge of ir.edges.values()) {
      if (edge.from.startsWith('src:')) continue
      expect(revealed.has(edge.id), edge.id).toBe(true)
    }
  })

  it('neuron view', () => {
    const vis = buildNeuronVis(ir)
    const steps = buildTimeline(ir, trace, 'neuron', 'forward')
    const revealed = new Set(steps.flatMap((s) => s.reveals.map((r) => r.visEdgeId)))
    for (const edge of vis.edges) {
      if (!edge.valueAnchor) continue
      const irEdge = ir.edges.get(edge.irEdgeId)!
      if (irEdge.from.startsWith('src:')) continue
      expect(revealed.has(edge.id), edge.id).toBe(true)
    }
  })
})
