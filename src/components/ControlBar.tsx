import { useMemo } from 'react'
import { useAppStore } from '../state/store'
import { datasetLoss } from '../engine/trace'
import { formatNum } from '../engine/format'

const SPEEDS = [0.25, 0.5, 1, 2, 4]

export function ControlBar() {
  const mode = useAppStore((s) => s.playback.mode)
  const playing = useAppStore((s) => s.playback.playing)
  const completedSteps = useAppStore((s) => s.playback.completedSteps)
  const speed = useAppStore((s) => s.playback.speed)
  const timeline = useAppStore((s) => s.timeline)
  const startAnim = useAppStore((s) => s.startAnim)
  const play = useAppStore((s) => s.play)
  const pause = useAppStore((s) => s.pause)
  const stepOnce = useAppStore((s) => s.stepOnce)
  const resetAnim = useAppStore((s) => s.resetAnim)
  const skipToEnd = useAppStore((s) => s.skipToEnd)
  const seek = useAppStore((s) => s.seek)
  const setSpeed = useAppStore((s) => s.setSpeed)
  const fastRunning = useAppStore((s) => s.training.fastRunning)

  const sampleIndex = useAppStore((s) => s.sampleIndex)
  const dataset = useAppStore((s) => s.dataset)
  const setSample = useAppStore((s) => s.setSample)
  const ir = useAppStore((s) => s.ir)
  const net = useAppStore((s) => s.net)
  const trace = useAppStore((s) => s.trace)

  const family = useAppStore((s) => s.family)
  const hasAnim = mode !== 'idle' && timeline.length > 0
  const atEnd = completedSteps >= timeline.length
  const sample = dataset[sampleIndex]
  const batchMean = useMemo(() => datasetLoss(ir, net, dataset), [ir, net, dataset])
  const sampleLabel =
    family === 'rnn'
      ? `seq #${sampleIndex + 1}/${dataset.length} · ${ir.seqLen} steps`
      : `#${sampleIndex + 1}/${dataset.length} · x=(${sample.x.map(formatNum).join(', ')}) y=${formatNum(sample.y[0])}`

  return (
    <div className="controlbar">
      <div className="group">
        {(['forward', 'backward', 'full'] as const).map((m) => (
          <button
            key={m}
            className={`btn ${mode === m ? 'active' : ''}`}
            disabled={fastRunning}
            onClick={() => startAnim(m)}
            title={
              m === 'forward'
                ? 'Animate the forward pass'
                : m === 'backward'
                  ? 'Animate gradients flowing backwards'
                  : 'Forward pass, then backward pass'
            }
          >
            {m === 'forward' ? 'Forward' : m === 'backward' ? 'Backward' : 'Full pass'}
          </button>
        ))}
      </div>
      <div className="divider" />
      <div className="group">
        <button className="btn icon" disabled={!hasAnim} onClick={resetAnim} title="Restart (⏮)">
          ⏮
        </button>
        <button
          className="btn icon"
          disabled={!hasAnim || completedSteps === 0}
          onClick={() => seek(completedSteps - 1)}
          title="Back one step (←)"
        >
          ◀
        </button>
        <button
          className="btn icon"
          disabled={!hasAnim || (atEnd && !playing)}
          onClick={playing ? pause : play}
          title="Play / pause (space)"
        >
          {playing ? '⏸' : '▶'}
        </button>
        <button
          className="btn icon"
          disabled={!hasAnim || atEnd}
          onClick={stepOnce}
          title="One step (→)"
        >
          ▶|
        </button>
        <button className="btn icon" disabled={!hasAnim || atEnd} onClick={skipToEnd} title="Skip to end">
          ⏭
        </button>
        <span className="progress-label">
          {hasAnim ? `${completedSteps}/${timeline.length}` : '—'}
        </span>
        <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} title="Speed">
          {SPEEDS.map((s) => (
            <option key={s} value={s}>
              {s}×
            </option>
          ))}
        </select>
      </div>
      <div className="divider" />
      <div className="group">
        <button
          className="btn icon"
          disabled={fastRunning}
          onClick={() => setSample(sampleIndex - 1)}
          title="Previous sample"
        >
          ‹
        </button>
        <span className="progress-label" style={{ minWidth: 150 }}>
          {sampleLabel}
        </span>
        <button
          className="btn icon"
          disabled={fastRunning}
          onClick={() => setSample(sampleIndex + 1)}
          title="Next sample"
        >
          ›
        </button>
        <span
          className="progress-label"
          style={{ minWidth: 0 }}
          title="Loss of the current sample vs. the mean over the whole batch (see the Loss panel for per-sample bars)"
        >
          L={formatNum(trace.loss)} · batch L̄={formatNum(batchMean)}
        </span>
      </div>
    </div>
  )
}
