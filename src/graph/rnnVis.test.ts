import { describe, expect, it } from 'vitest'
import { buildRnnIR, type RnnConfig } from '../engine/buildRnnIR'
import { initNetwork } from '../engine/network'
import { computeTrace } from '../engine/trace'
import { buildRnnVis } from './buildRnnVis'
import { buildTimeline } from './timeline'

const CONFIGS: RnnConfig[] = [
  { inputSize: 1, hidden: 1, outputSize: 1, seqLen: 4, activation: 'tanh', outputActivation: 'linear', loss: 'mse', seed: 1, recurrentScale: 1.4 },
  { inputSize: 1, hidden: 2, outputSize: 1, seqLen: 6, activation: 'tanh', outputActivation: 'sigmoid', loss: 'bce', seed: 2, recurrentScale: 0.6 },
]

function makeCase(cfg: RnnConfig) {
  const ir = buildRnnIR(cfg)
  const net = initNetwork(ir)
  const sample = { x: Array.from({ length: cfg.seqLen * cfg.inputSize }, (_, i) => 0.3 - 0.1 * i), y: [0.2] }
  return { ir, vis: buildRnnVis(ir), trace: computeTrace(ir, net, sample) }
}

describe.each(CONFIGS.map((c) => [`H${c.hidden}T${c.seqLen}`, c] as const))(
  'RNN vis/timeline invariants (%s)',
  (_name, cfg) => {
    const { ir, vis, trace } = makeCase(cfg)

    it('every IR edge has a vis edge; every op has a vis node', () => {
      for (const e of ir.edges.values()) expect(vis.edgeById.has(e.id), e.id).toBe(true)
      for (const opId of ir.topoOrder) expect(vis.nodeById.has(opId), opId).toBe(true)
    })

    it('every timeline step references existing vis elements', () => {
      for (const mode of ['forward', 'backward', 'full'] as const) {
        for (const step of buildTimeline(ir, trace, 'layer', mode)) {
          if (step.focusNodeId) expect(vis.nodeById.has(step.focusNodeId), step.focusNodeId).toBe(true)
          for (const p of step.pulses) expect(vis.edgeById.has(p.visEdgeId), p.visEdgeId).toBe(true)
          for (const r of step.reveals) expect(vis.edgeById.has(r.visEdgeId), r.visEdgeId).toBe(true)
        }
      }
    })

    it('backward reveals every gradient once, after its upstream', () => {
      const steps = buildTimeline(ir, trace, 'layer', 'backward')
      const revealed = new Set<string>()
      for (let i = 0; i < trace.events.length; i++) {
        const ev = trace.events[i]
        if (ev.kind !== 'seed') expect(revealed.has(ev.upstreamEdgeId), ev.upstreamEdgeId).toBe(true)
        for (const r of steps[i].reveals) {
          expect(revealed.has(r.visEdgeId)).toBe(false)
          revealed.add(r.visEdgeId)
        }
      }
      for (const e of ir.edges.values()) {
        if (e.role === 'target') continue
        expect(revealed.has(e.id), e.id).toBe(true)
      }
    })

    it('forward reveals every computed value', () => {
      const revealed = new Set(
        buildTimeline(ir, trace, 'layer', 'forward').flatMap((s) => s.reveals.map((r) => r.visEdgeId)),
      )
      for (const e of ir.edges.values()) {
        if (e.from.startsWith('src:')) continue
        expect(revealed.has(e.id), e.id).toBe(true)
      }
    })
  },
)
