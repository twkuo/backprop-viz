import { useCallback, useEffect, useRef, type RefObject } from 'react'

interface Transform {
  x: number
  y: number
  k: number
}

/**
 * Wheel-zoom around the cursor + drag-pan + fit. The transform is applied
 * imperatively to the content <g> so panning never re-renders React.
 */
export function usePanZoom(
  svgRef: RefObject<SVGSVGElement | null>,
  gRef: RefObject<SVGGElement | null>,
  contentW: number,
  contentH: number,
) {
  const t = useRef<Transform>({ x: 0, y: 0, k: 1 })
  const drag = useRef<{ px: number; py: number } | null>(null)

  const apply = useCallback(() => {
    gRef.current?.setAttribute(
      'transform',
      `translate(${t.current.x}, ${t.current.y}) scale(${t.current.k})`,
    )
  }, [gRef])

  const fit = useCallback(() => {
    const svg = svgRef.current
    if (!svg) return
    const { width, height } = svg.getBoundingClientRect()
    if (width === 0 || height === 0) return
    const k = Math.min(Math.min(width / contentW, height / contentH) * 0.96, 1.35)
    t.current = {
      k,
      x: (width - contentW * k) / 2,
      y: Math.max(4, (height - contentH * k) / 2 - 14),
    }
    apply()
  }, [svgRef, contentW, contentH, apply])

  // fit when content changes & on resize
  useEffect(() => {
    fit()
    const svg = svgRef.current
    if (!svg) return
    const ro = new ResizeObserver(() => fit())
    ro.observe(svg)
    return () => ro.disconnect()
  }, [fit, svgRef])

  // non-passive wheel handler so we can preventDefault
  useEffect(() => {
    const svg = svgRef.current
    if (!svg) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      const rect = svg.getBoundingClientRect()
      const px = e.clientX - rect.left
      const py = e.clientY - rect.top
      const { x, y, k } = t.current
      const k2 = Math.min(3, Math.max(0.2, k * Math.exp(-e.deltaY * 0.0013)))
      t.current = {
        k: k2,
        x: px - ((px - x) / k) * k2,
        y: py - ((py - y) / k) * k2,
      }
      apply()
    }
    svg.addEventListener('wheel', onWheel, { passive: false })
    return () => svg.removeEventListener('wheel', onWheel)
  }, [svgRef, apply])

  const onPointerDown = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      const target = e.target as Element
      if (target.closest('.node, .chip, .edge-hit')) return
      drag.current = { px: e.clientX, py: e.clientY }
      svgRef.current?.classList.add('panning')
      svgRef.current?.setPointerCapture(e.pointerId)
    },
    [svgRef],
  )

  const onPointerMove = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      if (!drag.current) return
      t.current.x += e.clientX - drag.current.px
      t.current.y += e.clientY - drag.current.py
      drag.current = { px: e.clientX, py: e.clientY }
      apply()
    },
    [apply],
  )

  const onPointerUp = useCallback(
    (e: React.PointerEvent<SVGSVGElement>) => {
      drag.current = null
      svgRef.current?.classList.remove('panning')
      svgRef.current?.releasePointerCapture(e.pointerId)
    },
    [svgRef],
  )

  return { fit, onPointerDown, onPointerMove, onPointerUp }
}
