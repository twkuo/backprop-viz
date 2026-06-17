import type { GraphIR } from './graphIR'
import { paramOf } from './graphIR'
import type { Tensor } from './tensor'
import { addInto, clone, zeros } from './tensor'
import { gaussian, mulberry32 } from './rng'

/** The trainable state: one tensor per unique parameter name ('W1','b1',… or 'W_hh'…). */
export interface Network {
  params: Map<string, Tensor>
}

/**
 * Seeded init, driven by the IR's ParamSpec list: He (√(2/fanIn)) for ReLU,
 * Xavier (√(2/(fanIn+fanOut))) otherwise, both × weightScale; biases get a small
 * random value (exact zeros leave symmetric toy datasets on an attracting saddle).
 * Specs are consumed in order so the RNG draw sequence — and seeded test
 * constants — stay identical to the original feedforward init.
 */
export function initNetwork(ir: GraphIR): Network {
  const rand = gaussian(mulberry32(ir.config.seed))
  const scale = ir.config.weightScale ?? 1
  const params = new Map<string, Tensor>()
  for (const s of ir.params) {
    const t = zeros(s.shape[0], s.shape[1])
    if (s.init === 'bias') {
      t.data = t.data.map(() => rand() * 0.15)
    } else if (s.init === 'identity') {
      // deterministic (std)·I — exact spectral radius for the RNN recurrent weight
      const d = s.std ?? 1
      for (let i = 0; i < Math.min(s.shape[0], s.shape[1]); i++) t.data[i * s.shape[1] + i] = d
    } else if (s.init === 'std') {
      // explicit std (RNN recurrent weight) — already encodes its own scale knob
      t.data = t.data.map(() => rand() * (s.std ?? 1))
    } else {
      const std =
        (s.init === 'he' ? Math.sqrt(2 / s.fanIn) : Math.sqrt(2 / (s.fanIn + s.fanOut))) * scale
      t.data = t.data.map(() => rand() * std)
    }
    params.set(s.name, t)
  }
  return { params }
}

/**
 * Total gradient per trainable parameter = sum over all edges that read it.
 * For feedforward each name has one edge (a no-op sum); for shared RNN weights
 * (W_hh used at every time step) this is the BPTT accumulation.
 */
export function aggregateParamGrads(
  ir: GraphIR,
  grads: Map<string, Tensor>,
): Map<string, Tensor> {
  const out = new Map<string, Tensor>()
  for (const e of ir.edges.values()) {
    if (e.role !== 'param') continue
    const g = grads.get(e.id)
    if (!g) continue
    const name = paramOf(e)
    const acc = out.get(name)
    if (!acc) out.set(name, clone(g))
    else addInto(acc, g)
  }
  return out
}

/** Returns a NEW network with params ← params − lr·(aggregated grad). */
export function sgdStep(ir: GraphIR, net: Network, grads: Map<string, Tensor>, lr: number): Network {
  const totals = aggregateParamGrads(ir, grads)
  const params = new Map<string, Tensor>()
  for (const [id, p] of net.params) {
    const g = totals.get(id)
    if (!g) {
      params.set(id, { shape: p.shape, data: p.data.slice() })
      continue
    }
    params.set(id, { shape: p.shape, data: p.data.map((v, i) => v - lr * g.data[i]) })
  }
  return { params }
}
