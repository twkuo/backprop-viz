import { describe, expect, it } from 'vitest'
import { buildRnnIR, type RnnConfig } from './buildRnnIR'
import { aggregateParamGrads } from './network'
import { computeTrace } from './trace'
import { tensor } from './tensor'
import type { Network } from './network'

/**
 * Hand-derivable fixture: scalar RNN (H=I=O=1), T=2, linear output, MSE,
 * fixed weights. Forward values are re-derived independently with Math.tanh;
 * the backward structure (BPTT event order, ∂L/∂Whh@1 = 0 because h₀ = 0,
 * shared-weight summation) is asserted exactly.
 */
const CFG: RnnConfig = {
  inputSize: 1,
  hidden: 1,
  outputSize: 1,
  seqLen: 2,
  activation: 'tanh',
  outputActivation: 'linear',
  loss: 'mse',
  seed: 0,
  recurrentScale: 1,
}

const wxh = 0.5
const whh = 0.8
const bh = 0.1
const why = 1.2
const by = -0.2
const x1 = 0.6
const x2 = -0.4
const y = 0.3

function fixtureNet(): Network {
  return {
    params: new Map([
      ['W_xh', tensor(1, 1, [wxh])],
      ['W_hh', tensor(1, 1, [whh])],
      ['b_h', tensor(1, 1, [bh])],
      ['W_hy', tensor(1, 1, [why])],
      ['b_y', tensor(1, 1, [by])],
    ]),
  }
}

describe('RNN engine fixture (H=1, T=2, linear + MSE)', () => {
  const ir = buildRnnIR(CFG)
  const trace = computeTrace(ir, fixtureNet(), { x: [x1, x2], y: [y] })

  // independent forward
  const h1 = Math.tanh(wxh * x1 + whh * 0 + bh)
  const h2 = Math.tanh(wxh * x2 + whh * h1 + bh)
  const yhat = why * h2 + by
  const loss = (yhat - y) ** 2

  it('forward values match an independent computation', () => {
    expect(trace.values.get('h@1')!.data[0]).toBeCloseTo(h1, 12)
    expect(trace.values.get('h@2')!.data[0]).toBeCloseTo(h2, 12)
    expect(trace.values.get('Yhat')!.data[0]).toBeCloseTo(yhat, 12)
    expect(trace.loss).toBeCloseTo(loss, 12)
    expect(trace.values.get('h@0')!.data[0]).toBe(0)
  })

  it('∂L/∂Whh@1 = 0 because h₀ = 0 (the recurrent weight gets no gradient at step 1)', () => {
    expect(trace.grads.get('Whh@1')!.data[0]).toBe(0)
  })

  it('shared W_hh gradient = Σ over steps = its step-2 contribution alone', () => {
    const agg = aggregateParamGrads(ir, trace.grads).get('W_hh')!.data[0]
    const sum = trace.grads.get('Whh@1')!.data[0] + trace.grads.get('Whh@2')!.data[0]
    expect(agg).toBeCloseTo(sum, 12)
    expect(agg).toBeCloseTo(trace.grads.get('Whh@2')!.data[0], 12)
  })

  it('shared b_h gradient = δ_z1 + δ_z2', () => {
    const agg = aggregateParamGrads(ir, trace.grads).get('b_h')!.data[0]
    const sum = trace.grads.get('bh@1')!.data[0] + trace.grads.get('bh@2')!.data[0]
    expect(agg).toBeCloseTo(sum, 12)
  })

  it('emits BPTT events in reverse-topological (through-time) order', () => {
    expect(trace.events.map((e) => `${e.kind}:${e.targetEdgeId}`)).toEqual([
      'seed:L',
      'loss-input:Yhat',
      'bias-param:b_y',
      'bias-pass:ohy',
      'matmul-param:W_hy',
      'matmul-pass:h@2',
      'act-input:z@2',
      'bias-param:bh@2',
      'bias-pass:s@2',
      'add-pass-a:oxh@2',
      'add-pass-b:ohh@2',
      'matmul-param:Whh@2',
      'matmul-pass:h@1',
      'matmul-param:Wxh@2',
      'matmul-pass:x@2',
      'act-input:z@1',
      'bias-param:bh@1',
      'bias-pass:s@1',
      'add-pass-a:oxh@1',
      'add-pass-b:ohh@1',
      'matmul-param:Whh@1',
      'matmul-pass:h@0',
      'matmul-param:Wxh@1',
      'matmul-pass:x@1',
    ])
  })
})
