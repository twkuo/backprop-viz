import { useMemo, useRef } from 'react'
import { useAppStore } from '../state/store'
import { activeStepIndex, computeDisplay, relatedIds } from '../state/selectors'
import { neuronViewAllowed } from '../graph/buildNeuronVis'
import { EdgePath } from './EdgeView'
import { EdgeChips } from './EdgeChips'
import { NodeView } from './NodeView'
import { PulseOverlay } from './PulseOverlay'
import { usePanZoom } from './usePanZoom'

export function GraphCanvas() {
  const visGraph = useAppStore((s) => s.visGraph)
  const ir = useAppStore((s) => s.ir)
  const config = useAppStore((s) => s.config)
  const trace = useAppStore((s) => s.trace)
  const timeline = useAppStore((s) => s.timeline)
  const completedSteps = useAppStore((s) => s.playback.completedSteps)
  const mode = useAppStore((s) => s.playback.mode)
  const playing = useAppStore((s) => s.playback.playing)
  const reveal = useAppStore((s) => s.reveal)
  const view = useAppStore((s) => s.view)
  const hover = useAppStore((s) => s.hover)
  const pinned = useAppStore((s) => s.pinned)
  const flashToken = useAppStore((s) => s.flashToken)
  const setHover = useAppStore((s) => s.setHover)
  const setPinned = useAppStore((s) => s.setPinned)
  const setView = useAppStore((s) => s.setView)

  const svgRef = useRef<SVGSVGElement>(null)
  const gRef = useRef<SVGGElement>(null)
  const { fit, onPointerDown, onPointerMove, onPointerUp } = usePanZoom(
    svgRef,
    gRef,
    visGraph.width,
    visGraph.height,
  )

  const display = useMemo(
    () => computeDisplay(visGraph, ir, timeline, completedSteps, mode, reveal),
    [visGraph, ir, timeline, completedSteps, mode, reveal],
  )

  const stepIdx = activeStepIndex(timeline, completedSteps, playing)
  const activeStep = stepIdx >= 0 ? timeline[stepIdx] : null
  const pulsing = useMemo(
    () => new Set(activeStep?.pulses.map((p) => p.visEdgeId) ?? []),
    [activeStep],
  )
  const focusId = activeStep?.focusNodeId ?? null

  const hoverTarget = hover ?? pinned
  const related = useMemo(
    () => (hoverTarget ? relatedIds(visGraph, ir, hoverTarget) : null),
    [visGraph, ir, hoverTarget],
  )

  const onElementClick = (id: string) => {
    const node = visGraph.nodeById.get(id)
    if (node && view === 'layer' && node.kind === 'op' && neuronViewAllowed(config)) {
      setView('neuron')
      return
    }
    setPinned(pinned === id ? null : id)
  }

  return (
    <svg
      ref={svgRef}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onClick={() => setPinned(null)}
      onDoubleClick={() => fit()}
    >
      <defs>
        <marker
          id="m-data"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0,0 L10,5 L0,10 z" fill="#9aa6b8" />
        </marker>
        <marker
          id="m-param"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="6.5"
          markerHeight="6.5"
          orient="auto-start-reverse"
        >
          <path d="M0,0 L10,5 L0,10 z" fill="#b39bf0" />
        </marker>
      </defs>
      <g ref={gRef}>
        <g className="headers">
          {visGraph.headers.map((h) => (
            <text key={h.label} className="col-header" x={h.x} y={34} textAnchor="middle">
              {h.label}
            </text>
          ))}
        </g>
        <g className="edges">
          {visGraph.edges.map((edge) => (
            <EdgePath
              key={edge.id}
              edge={edge}
              energized={pulsing.has(edge.id) ? (activeStep!.direction === 'backward' ? 'b' : 'f') : null}
              dim={related !== null && !related.has(edge.id)}
              highlighted={related?.has(edge.id) ?? false}
              onHover={setHover}
              onClick={onElementClick}
            />
          ))}
        </g>
        <g className="nodes">
          {visGraph.nodes.map((node) => (
            <NodeView
              key={node.id}
              node={node}
              focus={node.id === focusId}
              dim={related !== null && !related.has(node.id)}
              highlighted={related?.has(node.id) ?? false}
              onHover={setHover}
              onClick={onElementClick}
            />
          ))}
        </g>
        <EdgeChips
          visGraph={visGraph}
          trace={trace}
          display={display}
          pulsing={pulsing}
          related={related}
          flashToken={flashToken}
          onHover={setHover}
          onClick={onElementClick}
        />
        <PulseOverlay />
      </g>
    </svg>
  )
}
