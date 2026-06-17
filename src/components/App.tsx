import { useEffect } from 'react'
import { useAppStore } from '../state/store'
import { animationDriver } from '../anim/driverInstance'
import { neuronViewAllowed } from '../graph/buildNeuronVis'
import { describeDivergence } from '../state/selectors'
import { formatNum, toSup } from '../engine/format'
import type { GraphIR } from '../engine/graphIR'
import type { Tensor } from '../engine/tensor'
import type { Network } from '../engine/network'
import { ConfigPanel } from './ConfigPanel'
import { GraphCanvas } from './GraphCanvas'
import { ControlBar } from './ControlBar'
import { StepExplanation } from './StepExplanation'
import { Inspector } from './Inspector'
import { LossChart } from './LossChart'
import { GradientByLayer } from './GradientByLayer'
import { GradientByTime } from './GradientByTime'

export default function App() {
  useEffect(() => {
    animationDriver.start()
    return () => animationDriver.stop()
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement
      if (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA') return
      const s = useAppStore.getState()
      if (e.key === ' ') {
        e.preventDefault()
        if (s.playback.playing) s.pause()
        else s.play()
      } else if (e.key === 'ArrowRight') {
        e.preventDefault()
        s.stepOnce()
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault()
        s.seek(s.playback.completedSteps - 1)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  const family = useAppStore((s) => s.family)
  return (
    <div className="app">
      <Header />
      <div className="main">
        <ConfigPanel />
        <CanvasArea />
        <div className="side right">
          <StepExplanation />
          {family === 'rnn' ? <GradientByTime /> : <GradientByLayer />}
          <Inspector />
          <LossChart />
        </div>
      </div>
    </div>
  )
}

function Header() {
  const family = useAppStore((s) => s.family)
  const setFamily = useAppStore((s) => s.setFamily)
  const fastRunning = useAppStore((s) => s.training.fastRunning)
  return (
    <header className="header">
      <h1>
        Backpropagation Visualizer <span>· computational graph: edges = variables, vertices = functions</span>
      </h1>
      <div className="seg family-toggle" title="Switch between a feedforward network and an unrolled RNN">
        <button
          className={family === 'ff' ? 'on' : ''}
          disabled={fastRunning}
          onClick={() => setFamily('ff')}
        >
          Feed-forward
        </button>
        <button
          className={family === 'rnn' ? 'on' : ''}
          disabled={fastRunning}
          onClick={() => setFamily('rnn')}
        >
          RNN (BPTT)
        </button>
      </div>
      <div className="legend">
        <span className="key">
          <span className="swatch" style={{ background: 'var(--c-value)' }} /> forward value
        </span>
        <span className="key">
          <span className="swatch" style={{ background: 'var(--c-grad)' }} /> gradient ∂L/∂·
        </span>
        <span className="key">
          <span className="swatch" style={{ background: 'var(--c-param)', borderRadius: 2 }} /> parameter
          (trainable)
        </span>
        <span className="key">
          <span
            className="swatch"
            style={{ background: '#5b6b85', borderRadius: '50%', width: 8, height: 8 }}
          />{' '}
          fork — gradients add
        </span>
        <span className="key">
          <span className="swatch" style={{ background: 'var(--c-focus)' }} /> active vertex
        </span>
      </div>
    </header>
  )
}

function CanvasArea() {
  const family = useAppStore((s) => s.family)
  const view = useAppStore((s) => s.view)
  const setView = useAppStore((s) => s.setView)
  const config = useAppStore((s) => s.config)
  const ir = useAppStore((s) => s.ir)
  const diverged = useAppStore((s) => s.training.diverged)
  const resetWeights = useAppStore((s) => s.resetWeights)
  const activeExample = useAppStore((s) => s.activeExample)
  const reveal = useAppStore((s) => s.reveal)
  const mode = useAppStore((s) => s.playback.mode)
  const net = useAppStore((s) => s.net)
  const trace = useAppStore((s) => s.trace)
  const lastLoss = useAppStore((s) => s.training.lossHistory[s.training.lossHistory.length - 1])
  const neuronOk = family === 'ff' && neuronViewAllowed(config)
  const topologyOnly = mode === 'idle' && !reveal.values && !reveal.grads

  return (
    <div className="canvas-host">
      <GraphCanvas />
      {activeExample ? (
        <div className="canvas-badge">
          <span className="dot" />
          Example: <b>{activeExample.name}</b>
        </div>
      ) : family === 'rnn' ? (
        <div className="canvas-badge">
          <span className="dot" />
          <b>RNN</b> unrolled over {ir.seqLen} time steps
        </div>
      ) : null}
      {family === 'ff' && (
        <div className="canvas-tools">
          <div className="seg">
            <button className={view === 'layer' ? 'on' : ''} onClick={() => setView('layer')}>
              Layer ops
            </button>
            <button
              className={view === 'neuron' ? 'on' : ''}
              disabled={!neuronOk}
              title={neuronOk ? 'Expand every neuron' : 'Network too large for the neuron view (≤3 hidden layers, ≤5 neurons each)'}
              onClick={() => setView('neuron')}
            >
              Neurons
            </button>
          </div>
        </div>
      )}
      {topologyOnly && (
        <div className="canvas-hint">
          Topology only — no pass has run yet. Press <b>▶ Forward</b> to compute the values, then{' '}
          <b>Backward</b> for the gradients (or <b>Full pass</b> for both).
        </div>
      )}
      {diverged && (
        <div className="banner">
          <span>{divergenceMessage(ir, net, trace.grads, lastLoss)}</span>
          <button className="btn danger" onClick={resetWeights}>
            Reset weights
          </button>
        </div>
      )}
      <ControlBar />
    </div>
  )
}

/** 'W2' → 'W²', 'b3' → 'b³', with the layer number. */
function paramLabel(id: string): { name: string; layer: number | null } {
  const m = id.match(/^([Wb])(\d+)$/)
  if (!m) return { name: id, layer: null }
  return { name: m[1] + toSup(Number(m[2])), layer: Number(m[2]) }
}

/** Banner text that pinpoints where the blow-up is: the trigger + the steepest weight gradient. */
function divergenceMessage(
  ir: GraphIR,
  net: Network,
  grads: Map<string, Tensor>,
  loss: number,
): string {
  const info = describeDivergence(ir, net, grads, loss)
  let headline: string
  if (info.worstParam) {
    const { name } = paramLabel(info.worstParam.id)
    headline = `parameter ${name} overflowed to ${formatNum(info.worstParam.value)}`
  } else if (info.lossOverflow) {
    headline = `the loss blew up to ${formatNum(info.loss)}`
  } else {
    headline = 'training diverged'
  }
  let detail = ''
  if (info.worstGrad) {
    const { name, layer } = paramLabel(info.worstGrad.id)
    const where = layer ? ` (layer ${layer})` : ''
    detail = ` Steepest partial derivative: ∂L/∂${name} = ${formatNum(info.worstGrad.value)}${where}.`
  }
  return `Gradients exploded — ${headline}.${detail} Lower the learning rate or reset the weights.`
}
