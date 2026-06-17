import type { AppState } from '../state/store'
import { pathRegistry } from './pathRegistry'

/** Structural slice of the zustand store the driver needs. */
interface DriverStore {
  getState(): AppState
  subscribe<U>(
    selector: (s: AppState) => U,
    listener: (sel: U, prev: U) => void,
    options?: { equalityFn?: (a: U, b: U) => boolean },
  ): () => void
}

const POOL_SIZE = 40
const STAGGER = 0.06

/**
 * Owns the per-frame pulse motion. Runs a rAF loop that moves pooled SVG
 * circles along edge paths — React never renders during a step, only at step
 * boundaries via store.commitStepComplete().
 */
export class AnimationDriver {
  private pool: SVGCircleElement[] = []
  private raf = 0
  private stepStart = 0
  private pausedElapsed = 0
  private trackedStep = -1
  private unsubscribe: (() => void) | null = null

  constructor(private store: DriverStore) {}

  start(): void {
    if (this.unsubscribe) return
    this.unsubscribe = this.store.subscribe(
      (s) => [s.playback.playing, s.playback.completedSteps, s.timeline] as const,
      () => this.sync(),
      { equalityFn: (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2] },
    )
    this.sync()
  }

  stop(): void {
    this.unsubscribe?.()
    this.unsubscribe = null
    this.cancel()
    this.hidePulses()
  }

  attachOverlay(g: SVGGElement): void {
    this.pool = []
    g.replaceChildren()
    for (let i = 0; i < POOL_SIZE; i++) {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle')
      c.setAttribute('r', '5.5')
      c.setAttribute('class', 'pulse')
      c.style.display = 'none'
      g.appendChild(c)
      this.pool.push(c)
    }
  }

  detachOverlay(): void {
    this.pool = []
  }

  private sync(): void {
    const s = this.store.getState()
    if (s.playback.completedSteps !== this.trackedStep) {
      // external jump (seek / reset / new timeline) — drop partial progress
      this.pausedElapsed = 0
      this.trackedStep = -1
      if (!s.playback.playing) this.hidePulses()
    }
    if (s.playback.playing && !this.raf) {
      this.stepStart = performance.now() - this.pausedElapsed
      this.raf = requestAnimationFrame(this.tick)
    } else if (!s.playback.playing && this.raf) {
      this.cancel() // keep frozen pulses visible while paused mid-step
    }
  }

  private cancel(): void {
    if (this.raf) cancelAnimationFrame(this.raf)
    this.raf = 0
  }

  private hidePulses(): void {
    for (const c of this.pool) c.style.display = 'none'
  }

  private tick = (now: number): void => {
    const s = this.store.getState()
    const step = s.timeline[s.playback.completedSteps]
    if (!s.playback.playing || !step) {
      this.raf = 0
      this.hidePulses()
      return
    }
    if (this.trackedStep !== s.playback.completedSteps) {
      this.trackedStep = s.playback.completedSteps
      this.stepStart = now - this.pausedElapsed
      this.preparePulses(step.direction, step.pulses.length)
    }
    const dur = Math.max(120, step.durationMs / s.playback.speed)
    const elapsed = now - this.stepStart
    this.pausedElapsed = elapsed
    const p = Math.min(1, elapsed / dur)
    const K = step.pulses.length
    for (let k = 0; k < Math.min(K, this.pool.length); k++) {
      const pulse = step.pulses[k]
      const reg = pathRegistry.get(pulse.visEdgeId)
      const circle = this.pool[k]
      if (!reg || !reg.el.isConnected) {
        circle.style.display = 'none'
        continue
      }
      const pk = clamp01(p * (1 + STAGGER * (K - 1)) - STAGGER * k)
      const pt = reg.el.getPointAtLength((pulse.reverse ? 1 - pk : pk) * reg.length)
      circle.setAttribute('cx', String(pt.x))
      circle.setAttribute('cy', String(pt.y))
      circle.style.display = ''
      circle.style.opacity = pk === 0 || pk === 1 ? '0.35' : '1'
    }
    if (p >= 1) {
      this.pausedElapsed = 0
      this.trackedStep = -1
      // keep this.raf non-zero across the commit so sync() never starts a second loop
      this.raf = requestAnimationFrame(this.tick)
      s.commitStepComplete()
      const after = this.store.getState()
      if (!after.playback.playing) {
        this.cancel()
        this.hidePulses()
        return
      }
      this.stepStart = performance.now()
      return
    }
    this.raf = requestAnimationFrame(this.tick)
  }

  private preparePulses(direction: 'forward' | 'backward', count: number): void {
    for (let k = 0; k < this.pool.length; k++) {
      const c = this.pool[k]
      if (k < count) {
        c.setAttribute('fill', direction === 'backward' ? 'var(--c-grad)' : 'var(--c-value)')
      } else {
        c.style.display = 'none'
      }
    }
  }
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v
}
