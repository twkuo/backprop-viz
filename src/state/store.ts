import { create } from 'zustand'
import { subscribeWithSelector } from 'zustand/middleware'
import { buildGraphIR, type GraphIR, type NetworkConfig } from '../engine/graphIR'
import { buildRnnIR, generateRnnDataset, type RnnConfig } from '../engine/buildRnnIR'
import { initNetwork, sgdStep, type Network } from '../engine/network'
import { computeTrace, datasetLoss, paramsDiverged, type Trace } from '../engine/trace'
import { trainSteps } from '../engine/train'
import { DATASETS, type DatasetKind } from '../engine/datasets'
import type { Sample } from '../engine/forward'
import { buildLayerVis } from '../graph/buildLayerVis'
import { buildNeuronVis, neuronViewAllowed } from '../graph/buildNeuronVis'
import { buildRnnVis } from '../graph/buildRnnVis'
import { buildTimeline, type AnimMode, type TimelineStep } from '../graph/timeline'
import type { ViewKind, VisGraph } from '../graph/visTypes'
import { type ActiveExample, type ExamplePreset, type RnnExamplePreset } from './examples'

export type ModelFamily = 'ff' | 'rnn'

export interface ConfigDraft {
  datasetKind: DatasetKind
  hidden: number[]
  activation: 'relu' | 'sigmoid' | 'tanh'
  loss: 'mse' | 'bce'
  seed: number
  /** Init weight-scale multiplier (1 = standard He/Xavier). */
  weightScale: number
}

export interface PlaybackState {
  mode: AnimMode
  completedSteps: number
  playing: boolean
  playUntil: number
  speed: number
  applyTrainStepOnFinish: boolean
}

export interface TrainingState {
  lossHistory: number[]
  stepCount: number
  fastRunning: boolean
  diverged: boolean
}

/**
 * What the graph is allowed to show. A freshly built network reveals nothing
 * (topology only) — the user runs the forward pass to reveal values and the
 * backward pass to reveal gradients.
 */
export interface RevealState {
  values: boolean
  grads: boolean
}

export interface AppState {
  /** Feedforward vs unrolled RNN. */
  family: ModelFamily
  datasetKind: DatasetKind
  config: NetworkConfig
  /** Last applied feedforward draft (so switching family back rebuilds it). */
  ffDraft: ConfigDraft
  /** RNN configuration (used when family === 'rnn'). */
  rnnConfig: RnnConfig
  lr: number
  dataset: Sample[]
  sampleIndex: number
  net: Network
  ir: GraphIR
  trace: Trace
  view: ViewKind
  visGraph: VisGraph
  timeline: TimelineStep[]
  playback: PlaybackState
  training: TrainingState
  hover: string | null
  pinned: string | null
  flashToken: number
  /** Set when a one-click example is active; cleared on any manual config change. */
  activeExample: ActiveExample | null
  /** Whether values / gradients are revealed on the graph (topology-only until a pass runs). */
  reveal: RevealState

  applyConfig(draft: ConfigDraft): void
  applyExample(preset: ExamplePreset): void
  setFamily(family: ModelFamily): void
  applyRnnConfig(rnnConfig: RnnConfig): void
  applyRnnExample(preset: RnnExamplePreset): void
  setView(view: ViewKind): void
  setSample(index: number): void
  startAnim(mode: Exclude<AnimMode, 'idle'>, applyTrainStepOnFinish?: boolean): void
  play(): void
  pause(): void
  stepOnce(): void
  resetAnim(): void
  skipToEnd(): void
  seek(step: number): void
  setSpeed(speed: number): void
  commitStepComplete(): void
  trainOneAnimated(): void
  trainOne(): void
  trainFast(steps: number): Promise<void>
  stopFast(): void
  resetWeights(): void
  setLr(lr: number): void
  setHover(id: string | null): void
  setPinned(id: string | null): void
}

const IDLE_PLAYBACK: PlaybackState = {
  mode: 'idle',
  completedSteps: 0,
  playing: false,
  playUntil: 0,
  speed: 1,
  applyTrainStepOnFinish: false,
}

function buildConfig(draft: ConfigDraft): NetworkConfig {
  const ds = DATASETS[draft.datasetKind]
  return {
    inputSize: ds.inputSize,
    hidden: draft.hidden.slice(),
    outputSize: 1,
    activation: draft.activation,
    outputActivation: ds.outputActivation,
    loss: ds.task === 'regression' ? 'mse' : draft.loss,
    seed: draft.seed,
    weightScale: draft.weightScale,
  }
}

function buildVis(ir: GraphIR, view: ViewKind): VisGraph {
  if (ir.family === 'rnn') return buildRnnVis(ir)
  return view === 'layer' ? buildLayerVis(ir) : buildNeuronVis(ir)
}

const idleWorld = (ir: GraphIR, net: Network, dataset: Sample[], view: ViewKind, speed: number) => ({
  dataset,
  sampleIndex: 0,
  net,
  ir,
  trace: computeTrace(ir, net, dataset[0]),
  view,
  visGraph: buildVis(ir, view),
  timeline: [] as TimelineStep[],
  playback: { ...IDLE_PLAYBACK, speed },
  training: {
    lossHistory: [datasetLoss(ir, net, dataset)],
    stepCount: 0,
    fastRunning: false,
    diverged: false,
  },
  hover: null,
  pinned: null,
  reveal: { values: false, grads: false } as RevealState,
})

function freshWorld(draft: ConfigDraft, view: ViewKind, speed: number) {
  const config = buildConfig(draft)
  const dataset = DATASETS[draft.datasetKind].generate(draft.seed)
  const ir = buildGraphIR(config)
  const net = initNetwork(ir)
  const safeView = view === 'neuron' && !neuronViewAllowed(config) ? 'layer' : view
  return {
    family: 'ff' as ModelFamily,
    datasetKind: draft.datasetKind,
    config,
    ffDraft: draft,
    ...idleWorld(ir, net, dataset, safeView, speed),
  }
}

function freshWorldRnn(rnnConfig: RnnConfig, speed: number) {
  const ir = buildRnnIR(rnnConfig)
  const dataset = generateRnnDataset(rnnConfig)
  const net = initNetwork(ir)
  return {
    family: 'rnn' as ModelFamily,
    config: ir.config,
    rnnConfig,
    ...idleWorld(ir, net, dataset, 'layer' as ViewKind, speed),
  }
}

const DEFAULT_DRAFT: ConfigDraft = {
  datasetKind: 'xor',
  hidden: [4],
  activation: 'tanh',
  loss: 'bce',
  seed: 42,
  weightScale: 1,
}

const DEFAULT_RNN_CONFIG: RnnConfig = {
  inputSize: 1,
  hidden: 1,
  outputSize: 1,
  seqLen: 8,
  activation: 'tanh',
  outputActivation: 'linear',
  loss: 'mse',
  seed: 1,
  recurrentScale: 1.2,
}

export const useAppStore = create<AppState>()(
  subscribeWithSelector((set, get) => {
    /** Apply one SGD step from the current trace, advance the sample, refresh everything. */
    const applySgdAndAdvance = () => {
      const s = get()
      const net = sgdStep(s.ir, s.net, s.trace.grads, s.lr)
      const sampleIndex = (s.sampleIndex + 1) % s.dataset.length
      const trace = computeTrace(s.ir, net, s.dataset[sampleIndex])
      const loss = datasetLoss(s.ir, net, s.dataset)
      set({
        net,
        sampleIndex,
        trace,
        timeline: [],
        playback: { ...IDLE_PLAYBACK, speed: s.playback.speed },
        flashToken: s.flashToken + 1,
        reveal: { values: true, grads: true },
        training: {
          ...s.training,
          lossHistory: [...s.training.lossHistory, loss],
          stepCount: s.training.stepCount + 1,
          diverged: paramsDiverged(net.params, loss),
        },
      })
    }

    return {
      lr: 0.5,
      flashToken: 0,
      activeExample: null,
      rnnConfig: DEFAULT_RNN_CONFIG,
      ...freshWorld(DEFAULT_DRAFT, 'layer', 1),

      applyConfig(draft) {
        const s = get()
        const lr =
          draft.datasetKind !== s.datasetKind ? DATASETS[draft.datasetKind].suggestedLr : s.lr
        set({ ...freshWorld(draft, s.view, s.playback.speed), lr, activeExample: null })
      },

      applyExample(preset) {
        const s = get()
        const draft: ConfigDraft = {
          datasetKind: preset.datasetKind,
          hidden: preset.hidden.slice(),
          activation: preset.activation,
          loss: preset.loss,
          seed: preset.seed,
          weightScale: preset.weightScale,
        }
        // examples are deep → always land in the layer view (neuron view is capped)
        set({ ...freshWorld(draft, 'layer', s.playback.speed), lr: preset.lr, activeExample: preset })
      },

      setFamily(family) {
        const s = get()
        if (family === s.family) return
        if (family === 'rnn') {
          set({ ...freshWorldRnn(s.rnnConfig, s.playback.speed), lr: 0.05, activeExample: null })
        } else {
          set({
            ...freshWorld(s.ffDraft, 'layer', s.playback.speed),
            lr: DATASETS[s.ffDraft.datasetKind].suggestedLr,
            activeExample: null,
          })
        }
      },

      applyRnnConfig(rnnConfig) {
        const s = get()
        set({ ...freshWorldRnn(rnnConfig, s.playback.speed), activeExample: null })
      },

      applyRnnExample(preset) {
        const s = get()
        const rnnConfig: RnnConfig = {
          inputSize: 1,
          hidden: preset.hidden,
          outputSize: 1,
          seqLen: preset.seqLen,
          activation: preset.activation,
          outputActivation: preset.outputActivation,
          loss: preset.loss,
          seed: preset.seed,
          recurrentScale: preset.recurrentScale,
        }
        set({ ...freshWorldRnn(rnnConfig, s.playback.speed), lr: preset.lr, activeExample: preset })
      },

      setView(view) {
        const s = get()
        if (s.family === 'rnn') return // RNN has only the unrolled (layer) view
        if (view === s.view) return
        if (view === 'neuron' && !neuronViewAllowed(s.config)) return
        set({
          view,
          visGraph: buildVis(s.ir, view),
          timeline: [],
          playback: { ...IDLE_PLAYBACK, speed: s.playback.speed },
          hover: null,
          pinned: null,
        })
      },

      setSample(index) {
        const s = get()
        const sampleIndex = ((index % s.dataset.length) + s.dataset.length) % s.dataset.length
        set({
          sampleIndex,
          trace: computeTrace(s.ir, s.net, s.dataset[sampleIndex]),
          timeline: [],
          playback: { ...IDLE_PLAYBACK, speed: s.playback.speed },
        })
      },

      startAnim(mode, applyTrainStepOnFinish = false) {
        const s = get()
        const timeline = buildTimeline(s.ir, s.trace, s.view, mode)
        if (timeline.length === 0) return
        set({
          timeline,
          // running a pass reveals what it computes: forward → values, backward → both
          reveal: { values: true, grads: mode !== 'forward' },
          playback: {
            mode,
            completedSteps: 0,
            playing: true,
            playUntil: timeline.length,
            speed: s.playback.speed,
            applyTrainStepOnFinish,
          },
        })
      },

      play() {
        const s = get()
        if (s.playback.mode === 'idle' || s.playback.completedSteps >= s.timeline.length) return
        set({ playback: { ...s.playback, playing: true, playUntil: s.timeline.length } })
      },

      pause() {
        const s = get()
        set({ playback: { ...s.playback, playing: false } })
      },

      stepOnce() {
        const s = get()
        if (s.playback.mode === 'idle') return
        if (s.playback.playing) {
          // skip to the end of the in-flight step
          get().commitStepComplete()
          const after = get()
          set({ playback: { ...after.playback, playing: false } })
          return
        }
        if (s.playback.completedSteps >= s.timeline.length) return
        set({
          playback: {
            ...s.playback,
            playing: true,
            playUntil: s.playback.completedSteps + 1,
          },
        })
      },

      resetAnim() {
        const s = get()
        set({ playback: { ...s.playback, completedSteps: 0, playing: false, playUntil: 0 } })
      },

      skipToEnd() {
        const s = get()
        if (s.playback.mode === 'idle') return
        set({
          playback: { ...s.playback, completedSteps: s.timeline.length, playing: false },
        })
        if (s.playback.applyTrainStepOnFinish) applySgdAndAdvance()
      },

      seek(step) {
        const s = get()
        if (s.playback.mode === 'idle') return
        const completedSteps = Math.max(0, Math.min(s.timeline.length, Math.floor(step)))
        set({ playback: { ...s.playback, completedSteps, playing: false } })
      },

      setSpeed(speed) {
        const s = get()
        set({ playback: { ...s.playback, speed } })
      },

      commitStepComplete() {
        const s = get()
        if (s.playback.completedSteps >= s.timeline.length) return
        const completedSteps = s.playback.completedSteps + 1
        const finished = completedSteps >= s.timeline.length
        const playing = s.playback.playing && completedSteps < s.playback.playUntil && !finished
        set({ playback: { ...s.playback, completedSteps, playing } })
        if (finished && s.playback.applyTrainStepOnFinish) applySgdAndAdvance()
      },

      trainOneAnimated() {
        get().startAnim('full', true)
      },

      trainOne() {
        const s = get()
        if (s.training.fastRunning || s.training.diverged) return
        applySgdAndAdvance()
      },

      async trainFast(steps) {
        const s0 = get()
        if (s0.training.fastRunning) return
        set({
          training: { ...s0.training, fastRunning: true },
          timeline: [],
          playback: { ...IDLE_PLAYBACK, speed: s0.playback.speed },
        })
        const CHUNK = 20
        let net = get().net
        let done = 0
        while (done < steps) {
          const s = get()
          if (!s.training.fastRunning) break
          const result = trainSteps(
            s.ir,
            net,
            s.dataset,
            s.lr,
            Math.min(CHUNK, steps - done),
            s.training.stepCount,
          )
          net = result.net
          done += result.lossPoints.length
          const cur = get()
          set({
            net,
            // refresh the displayed trace so chips/heatmaps evolve live during fast training
            trace: computeTrace(cur.ir, net, cur.dataset[cur.sampleIndex]),
            training: {
              ...cur.training,
              lossHistory: [...cur.training.lossHistory, ...result.lossPoints],
              stepCount: cur.training.stepCount + result.lossPoints.length,
              diverged: result.diverged,
            },
          })
          if (result.diverged) break
          await new Promise((r) => requestAnimationFrame(r))
        }
        const end = get()
        set({
          trace: computeTrace(end.ir, net, end.dataset[end.sampleIndex]),
          training: { ...end.training, fastRunning: false },
          flashToken: end.flashToken + 1,
          reveal: { values: true, grads: true },
        })
      },

      stopFast() {
        const s = get()
        set({ training: { ...s.training, fastRunning: false } })
      },

      resetWeights() {
        const s = get()
        const net = initNetwork(s.ir)
        const trace = computeTrace(s.ir, net, s.dataset[s.sampleIndex])
        set({
          net,
          trace,
          timeline: [],
          playback: { ...IDLE_PLAYBACK, speed: s.playback.speed },
          flashToken: s.flashToken + 1,
          reveal: { values: false, grads: false },
          training: {
            lossHistory: [datasetLoss(s.ir, net, s.dataset)],
            stepCount: 0,
            fastRunning: false,
            diverged: false,
          },
        })
      },

      setLr(lr) {
        set({ lr })
      },

      setHover(hover) {
        set({ hover })
      },

      setPinned(pinned) {
        set({ pinned })
      },
    }
  }),
)

// dev/debug convenience: inspect or drive the store from the browser console
declare global {
  interface Window {
    __appStore?: typeof useAppStore
  }
}
if (typeof window !== 'undefined') window.__appStore = useAppStore
