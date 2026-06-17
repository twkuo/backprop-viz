import { useAppStore } from '../state/store'
import { activeStepIndex } from '../state/selectors'
import { FormulaLines } from './FormulaLines'

export function StepExplanation() {
  const timeline = useAppStore((s) => s.timeline)
  const completedSteps = useAppStore((s) => s.playback.completedSteps)
  const playing = useAppStore((s) => s.playback.playing)
  const mode = useAppStore((s) => s.playback.mode)

  const idx = activeStepIndex(timeline, completedSteps, playing)
  const step = idx >= 0 ? timeline[idx] : null

  return (
    <div className="card">
      <h3>Current step</h3>
      {!step ? (
        <div className="hint">
          {mode === 'idle' ? (
            <>
              Press <b>Backward</b> in the control bar to watch the gradient flow backwards
              through the graph, vertex by vertex — or <b>Forward</b> / <b>Full pass</b> for the
              whole story. Use <b>Step</b> to move one vertex at a time.
            </>
          ) : (
            <>
              Ready — press <b>play</b> or <b>step</b> to begin.
            </>
          )}
        </div>
      ) : (
        <>
          <span className={`exp-step-badge ${step.direction}`}>
            {step.direction === 'backward' ? 'BACKWARD' : 'FORWARD'} · step {idx + 1}/{timeline.length}
          </span>
          <div className="exp-title">{step.explanation.title}</div>
          <FormulaLines lines={step.explanation.lines} />
          {step.explanation.note && <div className="exp-note">{step.explanation.note}</div>}
          {step.direction === 'backward' && (
            <div className="exp-roles">
              <span className="exp-part upstream">red</span> = upstream gradient ·{' '}
              <span className="exp-part local">purple</span> = local term ·{' '}
              <span className="exp-part result">bold</span> = result
            </div>
          )}
        </>
      )}
    </div>
  )
}
