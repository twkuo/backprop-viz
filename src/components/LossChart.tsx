import { useMemo } from 'react'
import { useAppStore } from '../state/store'
import { perSampleLosses } from '../engine/trace'
import { formatNum } from '../engine/format'

const W = 300
const HIST_H = 96
const BARS_H = 86
const PAD = 6

/** Per-sample losses of the current batch + the mean-loss training history. */
export function LossChart() {
  const ir = useAppStore((s) => s.ir)
  const net = useAppStore((s) => s.net)
  const dataset = useAppStore((s) => s.dataset)
  const sampleIndex = useAppStore((s) => s.sampleIndex)
  const setSample = useAppStore((s) => s.setSample)
  const fastRunning = useAppStore((s) => s.training.fastRunning)
  const lossHistory = useAppStore((s) => s.training.lossHistory)
  const stepCount = useAppStore((s) => s.training.stepCount)

  const losses = useMemo(() => perSampleLosses(ir, net, dataset), [ir, net, dataset])
  const finite = losses.filter(Number.isFinite)
  const mean = finite.length ? finite.reduce((a, b) => a + b, 0) / losses.length : NaN

  return (
    <div className="card">
      <h3>Loss — whole batch</h3>
      <div className="loss-now">
        L̄ = (1/{losses.length})·ΣLᵢ = <b>{formatNum(mean)}</b> · sample #{sampleIndex + 1}: L ={' '}
        {formatNum(losses[sampleIndex])}
      </div>
      <BatchBars
        losses={losses}
        mean={mean}
        sampleIndex={sampleIndex}
        onPick={fastRunning ? undefined : setSample}
      />
      <div className="hint" style={{ marginTop: 4 }}>
        One bar per sample at the current weights — click a bar to load that sample into the
        graph. Training is single-sample SGD; the curve below tracks the batch mean L̄ after every
        step.
      </div>
      <div className="loss-now" style={{ marginTop: 10 }}>
        history · {stepCount} SGD steps
      </div>
      <HistoryCurve lossHistory={lossHistory} />
    </div>
  )
}

function BatchBars({
  losses,
  mean,
  sampleIndex,
  onPick,
}: {
  losses: number[]
  mean: number
  sampleIndex: number
  onPick?: (i: number) => void
}) {
  const n = losses.length
  const max = Math.max(...losses.filter(Number.isFinite), 1e-9)
  const innerW = W - 2 * PAD
  const slot = innerW / n
  const barW = Math.max(2, Math.min(26, slot * 0.78))
  const baseY = BARS_H - PAD
  const scaleH = BARS_H - 2 * PAD - 10
  const meanY = baseY - (Math.min(mean, max) / max) * scaleH

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${BARS_H}`} style={{ display: 'block' }}>
      <rect x={0} y={0} width={W} height={BARS_H} fill="#f8fafd" rx={6} />
      {losses.map((l, i) => {
        const bad = !Number.isFinite(l)
        const h = bad ? scaleH : Math.max(1.5, (l / max) * scaleH)
        const x = PAD + i * slot + (slot - barW) / 2
        const selected = i === sampleIndex
        return (
          <g
            key={i}
            style={{ cursor: onPick ? 'pointer' : 'default' }}
            onClick={onPick ? () => onPick(i) : undefined}
          >
            <rect x={PAD + i * slot} y={0} width={slot} height={BARS_H} fill="transparent">
              <title>{`sample #${i + 1} · L = ${formatNum(l)}`}</title>
            </rect>
            <rect
              x={x}
              y={baseY - h}
              width={barW}
              height={h}
              rx={1.5}
              fill={bad ? '#f59e0b' : selected ? 'var(--c-value)' : '#c3cfdf'}
              pointerEvents="none"
            />
            {selected && (
              <rect
                x={PAD + i * slot + 0.5}
                y={1}
                width={slot - 1}
                height={BARS_H - 2}
                fill="none"
                stroke="var(--c-value)"
                strokeWidth={1}
                strokeDasharray="3 2"
                rx={3}
                pointerEvents="none"
              />
            )}
          </g>
        )
      })}
      {Number.isFinite(mean) && (
        <>
          <line
            x1={PAD}
            y1={meanY}
            x2={W - PAD}
            y2={meanY}
            stroke="var(--c-grad)"
            strokeWidth={1.2}
            strokeDasharray="5 3"
            pointerEvents="none"
          />
          <text
            x={W - PAD - 2}
            y={meanY - 4}
            textAnchor="end"
            fontSize={9.5}
            fill="var(--c-grad)"
            fontFamily="var(--mono)"
            pointerEvents="none"
          >
            L̄ = {formatNum(mean)}
          </text>
        </>
      )}
      <line x1={PAD} y1={baseY} x2={W - PAD} y2={baseY} stroke="#dde4ef" />
    </svg>
  )
}

function HistoryCurve({ lossHistory }: { lossHistory: number[] }) {
  const points = useMemo(() => {
    if (lossHistory.length < 2) return ''
    const stride = Math.max(1, Math.ceil(lossHistory.length / 400))
    const pts: string[] = []
    const max = Math.max(...lossHistory.filter(Number.isFinite), 1e-9)
    const n = lossHistory.length
    for (let i = 0; i < n; i += stride) {
      const v = lossHistory[i]
      if (!Number.isFinite(v)) continue
      const x = PAD + ((W - 2 * PAD) * i) / (n - 1)
      const y = HIST_H - PAD - (HIST_H - 2 * PAD) * (v / max)
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`)
    }
    return pts.join(' ')
  }, [lossHistory])

  return (
    <svg width="100%" viewBox={`0 0 ${W} ${HIST_H}`} style={{ display: 'block' }}>
      <rect x={0} y={0} width={W} height={HIST_H} fill="#f8fafd" rx={6} />
      <line x1={PAD} y1={HIST_H - PAD} x2={W - PAD} y2={HIST_H - PAD} stroke="#dde4ef" />
      {points && <polyline points={points} fill="none" stroke="var(--c-grad)" strokeWidth={1.7} />}
    </svg>
  )
}
