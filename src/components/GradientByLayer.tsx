import { useMemo } from 'react'
import { useAppStore } from '../state/store'
import { layerSignalNorms } from '../engine/trace'
import { formatNum } from '../engine/format'

const W = 300
const H = 120
const PAD = 8
const LABEL_H = 16

/**
 * ‖δˡ‖ = ‖∂L/∂zˡ‖ per layer on a log scale — the back-propagated signal the
 * chain rule multiplies layer to layer. Falling toward the input = vanishing,
 * rising toward the input = exploding.
 */
export function GradientByLayer() {
  const ir = useAppStore((s) => s.ir)
  const trace = useAppStore((s) => s.trace)
  const activeExample = useAppStore((s) => s.activeExample)
  const gradsRevealed = useAppStore((s) => s.reveal.grads)
  const diverged = useAppStore((s) => s.training.diverged)

  const norms = useMemo(() => layerSignalNorms(ir, trace.grads), [ir, trace])
  if (norms.length < 2) return null

  // After divergence the per-sample bars are meaningless (the shown sample may be
  // all-dead while a different one overflowed the dataset loss). Show the lesson.
  if (diverged) {
    return (
      <div className="card">
        <h3>Gradient signal by layer</h3>
        <div className="exp-note">
          💥 <b>Gradients exploded.</b> A single weight update overflowed and the loss is no longer
          finite — the huge back-propagated signal pushed the weights past the float range in one
          step. That is exactly the exploding-gradient failure. Lower the learning rate or reset the
          weights to continue.
        </div>
      </div>
    )
  }

  // topology only until a backward pass has actually computed the gradients
  if (!gradsRevealed) {
    return (
      <div className="card">
        <h3>Gradient signal by layer</h3>
        <div className="hint">
          Run the <b>Backward</b> pass (or <b>Full pass</b>, or train a step) to compute{' '}
          ‖δ‖ = ‖∂L/∂z‖ at each layer. Nothing is computed yet — the network only has its
          topology and initial weights.
          {activeExample && (
            <>
              {' '}
              <b>{activeExample.name}:</b> {activeExample.whatToSee}
            </>
          )}
        </div>
      </div>
    )
  }

  const deadCount = norms.filter((n) => n.norm === 0).length
  const overflowCount = norms.filter((n) => !Number.isFinite(n.norm)).length
  const logs = norms.map((n) => (n.norm > 0 && Number.isFinite(n.norm) ? Math.log10(n.norm) : null))
  const finiteLogs = logs.filter((v): v is number => v !== null)
  const maxLog = finiteLogs.length ? Math.max(...finiteLogs) : 0
  const minLog = finiteLogs.length ? Math.min(...finiteLogs) : 0
  const span = Math.max(maxLog - minLog, 1)

  const n = norms.length
  const innerW = W - 2 * PAD
  const slot = innerW / n
  const barW = Math.max(6, Math.min(34, slot * 0.66))
  const baseY = H - PAD - LABEL_H
  const scaleH = baseY - PAD - 12

  const first = norms[0].norm // input side
  const last = norms[n - 1].norm // output side
  const ratio = first > 0 && last > 0 ? last / first : NaN

  let trend: { text: string; cls: string } | null = null
  if (Number.isFinite(ratio)) {
    if (ratio > 5) {
      trend = {
        text: `Vanishing: the signal is ${formatNum(ratio)}× weaker at layer 1 than at the output — early layers barely learn.`,
        cls: 'warn',
      }
    } else if (ratio < 0.2) {
      trend = {
        text: `Exploding: the signal is ${formatNum(1 / ratio)}× stronger at layer 1 than at the output — training will blow up.`,
        cls: 'warn',
      }
    } else {
      trend = { text: 'Healthy: the signal magnitude stays comparable across layers.', cls: 'ok' }
    }
  }

  return (
    <div className="card">
      <h3>Gradient signal by layer</h3>
      <div className="hint" style={{ marginBottom: 6 }}>
        ‖δ‖ = ‖∂L/∂z‖ at each layer (log scale). Backprop multiplies this layer to layer.
      </div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
        <rect x={0} y={0} width={W} height={H} fill="#f8fafd" rx={6} />
        {norms.map((nrm, i) => {
          const lg = logs[i]
          const dead = nrm.norm === 0
          const overflow = !Number.isFinite(nrm.norm)
          // overflow → full red bar; dead → tiny gray stub; otherwise log-scaled
          const h = overflow
            ? scaleH
            : dead
              ? 3
              : Math.max(2, ((lg! - minLog + 0.4) / (span + 0.4)) * scaleH)
          const x = PAD + i * slot + (slot - barW) / 2
          return (
            <g key={i}>
              <rect x={PAD + i * slot} y={PAD} width={slot} height={baseY - PAD} fill="transparent">
                <title>{`layer ${nrm.layer} · ‖δ‖ = ${formatNum(nrm.norm)}`}</title>
              </rect>
              <rect
                x={x}
                y={baseY - h}
                width={barW}
                height={h}
                rx={2}
                fill={overflow ? '#ef4444' : dead ? '#cbd5e1' : 'var(--c-grad)'}
                opacity={overflow || dead ? 1 : 0.45 + 0.55 * ((lg! - minLog) / span)}
              />
              <text
                x={x + barW / 2}
                y={baseY - h - 3}
                textAnchor="middle"
                fontSize={8.5}
                fontFamily="var(--mono)"
                fill={overflow ? '#ef4444' : 'var(--muted)'}
              >
                {overflow ? '∞' : dead ? '0' : shortNum(nrm.norm)}
              </text>
              <text
                x={PAD + i * slot + slot / 2}
                y={H - 5}
                textAnchor="middle"
                fontSize={9.5}
                fill="var(--muted)"
              >
                L{nrm.layer}
              </text>
            </g>
          )
        })}
        <line x1={PAD} y1={baseY} x2={W - PAD} y2={baseY} stroke="#dde4ef" />
        <text x={PAD} y={H - 5} fontSize={8.5} fill="#aab4c6">
          input
        </text>
        <text x={W - PAD} y={H - 5} fontSize={8.5} fill="#aab4c6" textAnchor="end">
          output
        </text>
      </svg>
      {trend && !activeExample && (
        <div className={trend.cls === 'warn' ? 'exp-note' : 'insp-text'} style={{ marginTop: 6 }}>
          {trend.text}
        </div>
      )}
      {activeExample && (
        <div className="exp-note" style={{ marginTop: 6 }}>
          <b>{activeExample.name}.</b> {activeExample.whatToSee}
        </div>
      )}
      {overflowCount > 0 && (
        <div className="hint" style={{ marginTop: 4 }}>
          Red ∞ bars overflowed the float range — the gradients exploded.
        </div>
      )}
      {deadCount > 0 && (
        <div className="hint" style={{ marginTop: 4 }}>
          Gray 0 bars are dead: ‖δ‖ is exactly 0 there (e.g. every ReLU in that layer is off for
          this sample), so those weights receive no gradient — that <b>0</b> is correct, not a bug.
        </div>
      )}
    </div>
  )
}

/** Compact 2-char-ish magnitude for the bar label. */
function shortNum(x: number): string {
  if (x === 0) return '0'
  const e = Math.floor(Math.log10(Math.abs(x)))
  if (e >= -1 && e < 3) return formatNum(x)
  return `1e${e}`
}
