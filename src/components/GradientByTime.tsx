import { useMemo } from 'react'
import { useAppStore } from '../state/store'
import { timeSignalNorms } from '../engine/trace'
import { formatNum } from '../engine/format'

const W = 300
const H = 122
const PAD = 8
const LABEL_H = 16

/**
 * ‖∂L/∂hₜ‖ at each time step on a log scale — the back-propagated signal that
 * BPTT multiplies by Wₕₕᵀ at every step going back. Growing toward t=1 (left) =
 * exploding through time; shrinking toward t=1 = vanishing (the earliest steps,
 * the long-range memory, stop learning).
 */
export function GradientByTime() {
  const ir = useAppStore((s) => s.ir)
  const trace = useAppStore((s) => s.trace)
  const activeExample = useAppStore((s) => s.activeExample)
  const gradsRevealed = useAppStore((s) => s.reveal.grads)
  const diverged = useAppStore((s) => s.training.diverged)

  const norms = useMemo(() => timeSignalNorms(ir, trace.grads), [ir, trace])
  if (norms.length < 2) return null

  if (diverged) {
    return (
      <div className="card">
        <h3>Gradient through time</h3>
        <div className="exp-note">
          💥 <b>Gradients exploded.</b> A weight update overflowed and the loss is no longer finite —
          the signal multiplied by Wₕₕ at every step grew past the float range. Lower the learning
          rate, shorten the sequence, or reset the weights.
        </div>
      </div>
    )
  }

  if (!gradsRevealed) {
    return (
      <div className="card">
        <h3>Gradient through time</h3>
        <div className="hint">
          Run the <b>Backward</b> pass (or <b>Full pass</b>, or train a step) to compute{' '}
          ‖∂L/∂hₜ‖ at each time step — the gradient BPTT carries back through the sequence.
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

  const overflowCount = norms.filter((n) => !Number.isFinite(n.norm)).length
  const logs = norms.map((n) => (n.norm > 0 && Number.isFinite(n.norm) ? Math.log10(n.norm) : null))
  const finiteLogs = logs.filter((v): v is number => v !== null)
  const maxLog = finiteLogs.length ? Math.max(...finiteLogs) : 0
  const minLog = finiteLogs.length ? Math.min(...finiteLogs) : 0
  const span = Math.max(maxLog - minLog, 1)

  const n = norms.length
  const innerW = W - 2 * PAD
  const slot = innerW / n
  const barW = Math.max(5, Math.min(28, slot * 0.66))
  const baseY = H - PAD - LABEL_H
  const scaleH = baseY - PAD - 12

  const first = norms[0].norm // t = 1 (earliest, farthest back in BPTT)
  const last = norms[n - 1].norm // t = T (latest, nearest the loss)
  const ratio = first > 0 && last > 0 ? first / last : NaN

  let trend: { text: string; cls: string } | null = null
  if (Number.isFinite(ratio)) {
    if (ratio > 5) {
      trend = {
        text: `Exploding through time: ‖∂L/∂h‖ is ${formatNum(ratio)}× larger at t=1 than at t=T — every step back multiplies by Wₕₕ.`,
        cls: 'warn',
      }
    } else if (ratio < 0.2) {
      trend = {
        text: `Vanishing through time: ‖∂L/∂h‖ is ${formatNum(1 / ratio)}× smaller at t=1 — the earliest steps barely learn, so long-range dependencies are lost.`,
        cls: 'warn',
      }
    } else {
      trend = { text: 'Stable: the gradient keeps a comparable size across all time steps.', cls: 'ok' }
    }
  }

  return (
    <div className="card">
      <h3>Gradient through time</h3>
      <div className="hint" style={{ marginBottom: 6 }}>
        ‖∂L/∂hₜ‖ at each step (log scale). BPTT multiplies by Wₕₕ every step back.
      </div>
      <svg width="100%" viewBox={`0 0 ${W} ${H}`} style={{ display: 'block' }}>
        <rect x={0} y={0} width={W} height={H} fill="#f8fafd" rx={6} />
        {norms.map((nrm, i) => {
          const lg = logs[i]
          const overflow = !Number.isFinite(nrm.norm)
          const dead = nrm.norm === 0
          const h = overflow ? scaleH : dead ? 3 : Math.max(2, ((lg! - minLog + 0.4) / (span + 0.4)) * scaleH)
          const x = PAD + i * slot + (slot - barW) / 2
          return (
            <g key={i}>
              <rect x={PAD + i * slot} y={PAD} width={slot} height={baseY - PAD} fill="transparent">
                <title>{`t = ${nrm.t} · ‖∂L/∂h‖ = ${formatNum(nrm.norm)}`}</title>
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
                fontSize={8}
                fontFamily="var(--mono)"
                fill={overflow ? '#ef4444' : 'var(--muted)'}
              >
                {overflow ? '∞' : dead ? '0' : shortNum(nrm.norm)}
              </text>
              <text x={PAD + i * slot + slot / 2} y={H - 5} textAnchor="middle" fontSize={8.5} fill="var(--muted)">
                {nrm.t}
              </text>
            </g>
          )
        })}
        <line x1={PAD} y1={baseY} x2={W - PAD} y2={baseY} stroke="#dde4ef" />
        <text x={PAD} y={H - 5} fontSize={8} fill="#aab4c6">
          t=1 (earliest)
        </text>
        <text x={W - PAD} y={H - 5} fontSize={8} fill="#aab4c6" textAnchor="end">
          t=T (loss)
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
    </div>
  )
}

function shortNum(x: number): string {
  if (x === 0) return '0'
  const e = Math.floor(Math.log10(Math.abs(x)))
  if (e >= -1 && e < 3) return formatNum(x)
  return `1e${e}`
}
