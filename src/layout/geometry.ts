import type { Pt } from '../graph/visTypes'

export function linePath(p0: Pt, p1: Pt): string {
  return `M ${r2(p0.x)} ${r2(p0.y)} L ${r2(p1.x)} ${r2(p1.y)}`
}

export function cubicPath(p0: Pt, c0: Pt, c1: Pt, p1: Pt): string {
  return `M ${r2(p0.x)} ${r2(p0.y)} C ${r2(c0.x)} ${r2(c0.y)}, ${r2(c1.x)} ${r2(c1.y)}, ${r2(p1.x)} ${r2(p1.y)}`
}

export function lerpPt(p0: Pt, p1: Pt, t: number): Pt {
  return { x: p0.x + (p1.x - p0.x) * t, y: p0.y + (p1.y - p0.y) * t }
}

/** Unit vector from p0 toward p1. */
export function dir(p0: Pt, p1: Pt): Pt {
  const dx = p1.x - p0.x
  const dy = p1.y - p0.y
  const len = Math.hypot(dx, dy) || 1
  return { x: dx / len, y: dy / len }
}

/** Perpendicular of a unit vector that points "up" for a left→right tangent (SVG y-down). */
export function normalUp(t: Pt): Pt {
  return { x: t.y, y: -t.x }
}

export function offset(p: Pt, d: Pt, amount: number): Pt {
  return { x: p.x + d.x * amount, y: p.y + d.y * amount }
}

/** Point on the perimeter of a circle centered at c, toward target. */
export function circlePort(c: Pt, toward: Pt, r: number): Pt {
  const d = dir(c, toward)
  return { x: c.x + d.x * r, y: c.y + d.y * r }
}

function r2(v: number): number {
  return Math.round(v * 100) / 100
}
