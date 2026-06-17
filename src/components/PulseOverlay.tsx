import { useLayoutEffect, useRef } from 'react'
import { animationDriver } from '../anim/driverInstance'

/** Empty <g> handed to the AnimationDriver — pulse circles live here, outside React. */
export function PulseOverlay() {
  const ref = useRef<SVGGElement>(null)
  useLayoutEffect(() => {
    if (ref.current) animationDriver.attachOverlay(ref.current)
    return () => animationDriver.detachOverlay()
  }, [])
  return <g ref={ref} className="pulse-overlay" />
}
