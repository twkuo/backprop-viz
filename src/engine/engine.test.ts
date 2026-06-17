import { describe, expect, it } from 'vitest'
import { buildGraphIR, type NetworkConfig } from './graphIR'
import { computeTrace, datasetLoss, perSampleLosses } from './trace'
import { initNetwork } from './network'
import { DATASETS } from './datasets'
import { tensor } from './tensor'
import type { Network } from './network'

/**
 * Hand-derived fixture: 1–1–1 network, sigmoid hidden, linear output, MSE.
 * Every expected value below is written out from the chain rule directly,
 * independent of the engine's code paths.
 */
const FIXTURE_CONFIG: NetworkConfig = {
  inputSize: 1,
  hidden: [1],
  outputSize: 1,
  activation: 'sigmoid',
  outputActivation: 'linear',
  loss: 'mse',
  seed: 0,
}

export function fixtureNet(): Network {
  return {
    params: new Map([
      ['W1', tensor(1, 1, [0.5])],
      ['b1', tensor(1, 1, [0.1])],
      ['W2', tensor(1, 1, [-0.3])],
      ['b2', tensor(1, 1, [0.2])],
    ]),
  }
}

const x = 0.8
const y = 1.0
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

describe('engine fixture 1-1-1 (sigmoid + linear out + MSE)', () => {
  const ir = buildGraphIR(FIXTURE_CONFIG)
  const trace = computeTrace(ir, fixtureNet(), { x: [x], y: [y] })

  // hand-computed forward chain
  const zp1 = 0.5 * x
  const z1 = zp1 + 0.1
  const a1 = sigmoid(z1)
  const zp2 = -0.3 * a1
  const yhat = zp2 + 0.2
  const loss = (yhat - y) ** 2

  it('linear output omits the identity activation', () => {
    expect(ir.nodes.has('act2')).toBe(false)
    expect(ir.edges.get('Yhat')!.from).toBe('bias2')
    expect(ir.topoOrder).toEqual(['matmul1', 'bias1', 'act1', 'matmul2', 'bias2', 'loss'])
  })

  it('forward values match the hand computation', () => {
    expect(trace.values.get('Zp1')!.data[0]).toBeCloseTo(zp1, 12)
    expect(trace.values.get('Z1')!.data[0]).toBeCloseTo(z1, 12)
    expect(trace.values.get('A1')!.data[0]).toBeCloseTo(a1, 12)
    expect(trace.values.get('Zp2')!.data[0]).toBeCloseTo(zp2, 12)
    expect(trace.values.get('Yhat')!.data[0]).toBeCloseTo(yhat, 12)
    expect(trace.loss).toBeCloseTo(loss, 12)
    expect(trace.values.get('L')!.data[0]).toBeCloseTo(loss, 12)
  })

  // hand-computed backward chain
  const dYhat = 2 * (yhat - y)
  const dB2 = dYhat
  const dZp2 = dYhat
  const dW2 = dZp2 * a1
  const dA1 = -0.3 * dZp2
  const dZ1 = dA1 * (a1 * (1 - a1))
  const dB1 = dZ1
  const dZp1 = dZ1
  const dW1 = dZp1 * x
  const dX = 0.5 * dZp1

  it('gradients match the hand computation', () => {
    expect(trace.grads.get('L')!.data[0]).toBe(1)
    expect(trace.grads.get('Yhat')!.data[0]).toBeCloseTo(dYhat, 12)
    expect(trace.grads.get('b2')!.data[0]).toBeCloseTo(dB2, 12)
    expect(trace.grads.get('Zp2')!.data[0]).toBeCloseTo(dZp2, 12)
    expect(trace.grads.get('W2')!.data[0]).toBeCloseTo(dW2, 12)
    expect(trace.grads.get('A1')!.data[0]).toBeCloseTo(dA1, 12)
    expect(trace.grads.get('Z1')!.data[0]).toBeCloseTo(dZ1, 12)
    expect(trace.grads.get('b1')!.data[0]).toBeCloseTo(dB1, 12)
    expect(trace.grads.get('Zp1')!.data[0]).toBeCloseTo(dZp1, 12)
    expect(trace.grads.get('W1')!.data[0]).toBeCloseTo(dW1, 12)
    expect(trace.grads.get('X')!.data[0]).toBeCloseTo(dX, 12)
  })

  it('emits backward events in reverse topological order', () => {
    expect(trace.events.map((e) => `${e.kind}:${e.targetEdgeId}`)).toEqual([
      'seed:L',
      'loss-input:Yhat',
      'bias-param:b2',
      'bias-pass:Zp2',
      'matmul-param:W2',
      'matmul-pass:A1',
      'act-input:Z1',
      'bias-param:b1',
      'bias-pass:Zp1',
      'matmul-param:W1',
      'matmul-pass:X',
    ])
  })
})

describe('batch loss', () => {
  it('mean of perSampleLosses equals datasetLoss', () => {
    const ds = DATASETS.circle
    const config: NetworkConfig = {
      inputSize: ds.inputSize,
      hidden: [4, 3],
      outputSize: 1,
      activation: 'tanh',
      outputActivation: ds.outputActivation,
      loss: ds.defaultLoss,
      seed: 5,
    }
    const ir = buildGraphIR(config)
    const net = initNetwork(ir)
    const samples = ds.generate(5)
    const losses = perSampleLosses(ir, net, samples)
    expect(losses).toHaveLength(samples.length)
    const mean = losses.reduce((a, b) => a + b, 0) / losses.length
    expect(mean).toBeCloseTo(datasetLoss(ir, net, samples), 12)
  })
})

describe('sigmoid output + BCE wiring', () => {
  const config: NetworkConfig = { ...FIXTURE_CONFIG, outputActivation: 'sigmoid', loss: 'bce' }
  const ir = buildGraphIR(config)
  const trace = computeTrace(ir, fixtureNet(), { x: [x], y: [1] })

  it('keeps sigmoid and BCE as separate vertices', () => {
    expect(ir.nodes.get('act2')!.meta!.activation).toBe('sigmoid')
    expect(ir.edges.get('Z2')!.to).toBe('act2')
    expect(ir.edges.get('Yhat')!.from).toBe('act2')
  })

  it('shows the famous BCE×sigmoid cancellation: ∂L/∂z = ŷ − y', () => {
    const yhat = trace.values.get('Yhat')!.data[0]
    expect(trace.grads.get('Z2')!.data[0]).toBeCloseTo(yhat - 1, 10)
  })
})
