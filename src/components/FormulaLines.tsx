import type { ExplanationLine } from '../graph/explain'

/** Renders explanation/formula lines with role-colored spans (shared with the step panel). */
export function FormulaLines({ lines }: { lines: ExplanationLine[] }) {
  if (lines.length === 0) return null
  return (
    <div className="exp-lines">
      {lines.map((l, i) => (
        <div key={i} className="exp-line">
          {l.parts.map((p, j) => (
            <span key={j} className={`exp-part ${p.role}`}>
              {p.text}
            </span>
          ))}
        </div>
      ))}
    </div>
  )
}
