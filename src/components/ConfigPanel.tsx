import { useState } from 'react'
import { useAppStore, type ConfigDraft } from '../state/store'
import { DATASETS, type DatasetKind } from '../engine/datasets'
import { NEURON_MAX_HIDDEN_LAYERS, NEURON_MAX_WIDTH } from '../graph/buildNeuronVis'
import { formatNum } from '../engine/format'
import { EXAMPLES, EXAMPLES_RNN, type ExamplePreset, type RnnExamplePreset } from '../state/examples'

export function ConfigPanel() {
  const family = useAppStore((s) => s.family)
  return (
    <div className="side left">
      {family === 'rnn' ? <RnnConfigCard /> : <FfConfig />}
      <TrainControls />
    </div>
  )
}

// ---------------------------------------------------------------------------
// Feedforward configuration
// ---------------------------------------------------------------------------

function FfConfig() {
  const config = useAppStore((s) => s.config)
  const datasetKind = useAppStore((s) => s.datasetKind)
  const applyConfig = useAppStore((s) => s.applyConfig)
  const applyExample = useAppStore((s) => s.applyExample)
  const activeExample = useAppStore((s) => s.activeExample)
  const fastRunning = useAppStore((s) => s.training.fastRunning)

  const [draft, setDraft] = useState<ConfigDraft>({
    datasetKind,
    hidden: config.hidden.slice(),
    activation: config.activation,
    loss: config.loss,
    seed: config.seed,
    weightScale: config.weightScale ?? 1,
  })

  const onExample = (preset: ExamplePreset) => {
    setDraft({
      datasetKind: preset.datasetKind,
      hidden: preset.hidden.slice(),
      activation: preset.activation,
      loss: preset.loss,
      seed: preset.seed,
      weightScale: preset.weightScale,
    })
    applyExample(preset)
  }

  const ds = DATASETS[draft.datasetKind]
  const isRegression = ds.task === 'regression'
  const overCaps =
    draft.hidden.length > NEURON_MAX_HIDDEN_LAYERS || draft.hidden.some((n) => n > NEURON_MAX_WIDTH)

  const setHidden = (i: number, v: number) => {
    const hidden = draft.hidden.slice()
    hidden[i] = Math.max(1, Math.min(16, Math.round(v) || 1))
    setDraft({ ...draft, hidden })
  }
  const onDataset = (kind: DatasetKind) =>
    setDraft({ ...draft, datasetKind: kind, loss: DATASETS[kind].defaultLoss })

  return (
    <>
      <div className="card">
        <h3>Examples</h3>
        <div className="hint" style={{ marginBottom: 8 }}>
          One-click deep networks that make two classic training problems visible. See the “Gradient
          signal by layer” panel on the right.
        </div>
        {EXAMPLES.map((ex) => (
          <button
            key={ex.key}
            className={`btn example-btn ${activeExample?.key === ex.key ? 'active' : ''}`}
            disabled={fastRunning}
            onClick={() => onExample(ex)}
            title={ex.summary}
          >
            <b>{ex.name}</b>
            <span>{ex.summary}</span>
          </button>
        ))}
      </div>

      <div className="card">
        <h3>Dataset</h3>
        <div className="field">
          <select value={draft.datasetKind} onChange={(e) => onDataset(e.target.value as DatasetKind)}>
            {Object.values(DATASETS).map((d) => (
              <option key={d.kind} value={d.kind}>
                {d.displayName}
              </option>
            ))}
          </select>
          <div className="hint">{ds.description}</div>
          <div className="hint">
            Task: <b>{ds.task}</b> → output {ds.outputActivation === 'linear' ? 'linear' : 'sigmoid'},{' '}
            input size {ds.inputSize}.
          </div>
        </div>
      </div>

      <div className="card">
        <h3>Network</h3>
        <div className="field">
          <label>Hidden layers</label>
          {draft.hidden.map((n, i) => (
            <div className="layer-row" key={i}>
              <span className="hint">Layer {i + 1}</span>
              <input
                type="number"
                min={1}
                max={16}
                value={n}
                onChange={(e) => setHidden(i, Number(e.target.value))}
              />
              <span className="hint">neurons</span>
              <button
                className="btn icon"
                disabled={draft.hidden.length <= 1}
                onClick={() => setDraft({ ...draft, hidden: draft.hidden.filter((_, j) => j !== i) })}
                title="Remove layer"
              >
                ×
              </button>
            </div>
          ))}
          <div className="row">
            <button
              className="btn"
              disabled={draft.hidden.length >= 6}
              onClick={() => setDraft({ ...draft, hidden: [...draft.hidden, 3] })}
            >
              + Add hidden layer
            </button>
          </div>
          {overCaps && (
            <div className="hint">
              ⚠ Neuron view needs ≤ {NEURON_MAX_HIDDEN_LAYERS} hidden layers and ≤ {NEURON_MAX_WIDTH}{' '}
              neurons each — this network will only show the layer view.
            </div>
          )}
        </div>
        <div className="field">
          <label>Activation (hidden layers)</label>
          <select
            value={draft.activation}
            onChange={(e) => setDraft({ ...draft, activation: e.target.value as ConfigDraft['activation'] })}
          >
            <option value="tanh">Tanh</option>
            <option value="sigmoid">Sigmoid</option>
            <option value="relu">ReLU</option>
          </select>
        </div>
        <div className="field">
          <label>Loss function</label>
          <select
            value={isRegression ? 'mse' : draft.loss}
            disabled={isRegression}
            onChange={(e) => setDraft({ ...draft, loss: e.target.value as ConfigDraft['loss'] })}
          >
            <option value="mse">MSE — (ŷ − y)²</option>
            {!isRegression && <option value="bce">Binary Cross-Entropy</option>}
          </select>
          {isRegression && <div className="hint">Regression is locked to MSE.</div>}
        </div>
        <div className="field">
          <label>Init seed</label>
          <div className="row">
            <input
              type="number"
              value={draft.seed}
              style={{ width: 90 }}
              onChange={(e) => setDraft({ ...draft, seed: Math.round(Number(e.target.value)) || 0 })}
            />
            <button
              className="btn icon"
              title="Random seed"
              onClick={() => setDraft({ ...draft, seed: Math.floor(Math.random() * 10000) })}
            >
              🎲
            </button>
          </div>
        </div>
        <div className="field">
          <label>
            Init weight scale:{' '}
            <span style={{ fontFamily: 'var(--mono)' }}>{draft.weightScale.toFixed(1)}×</span>
          </label>
          <input
            type="range"
            min={0.2}
            max={4}
            step={0.1}
            value={draft.weightScale}
            onChange={(e) => setDraft({ ...draft, weightScale: Number(e.target.value) })}
          />
          <div className="hint">1× = standard He/Xavier init.</div>
        </div>
        <button className="btn primary" disabled={fastRunning} onClick={() => applyConfig(draft)}>
          Apply &amp; rebuild network
        </button>
      </div>
    </>
  )
}

// ---------------------------------------------------------------------------
// RNN configuration
// ---------------------------------------------------------------------------

interface RnnDraft {
  hidden: number
  seqLen: number
  recurrentScale: number
  activation: 'tanh' | 'linear' | 'relu'
  seed: number
}

function RnnConfigCard() {
  const rnnConfig = useAppStore((s) => s.rnnConfig)
  const applyRnnConfig = useAppStore((s) => s.applyRnnConfig)
  const applyRnnExample = useAppStore((s) => s.applyRnnExample)
  const activeExample = useAppStore((s) => s.activeExample)
  const fastRunning = useAppStore((s) => s.training.fastRunning)

  const [draft, setDraft] = useState<RnnDraft>({
    hidden: rnnConfig.hidden,
    seqLen: rnnConfig.seqLen,
    recurrentScale: rnnConfig.recurrentScale,
    activation: rnnConfig.activation,
    seed: rnnConfig.seed,
  })

  const apply = (d: RnnDraft) =>
    applyRnnConfig({
      inputSize: 1,
      hidden: d.hidden,
      outputSize: 1,
      seqLen: d.seqLen,
      activation: d.activation,
      outputActivation: 'linear',
      loss: 'mse',
      seed: d.seed,
      recurrentScale: d.recurrentScale,
    })

  const onExample = (preset: RnnExamplePreset) => {
    setDraft({
      hidden: preset.hidden,
      seqLen: preset.seqLen,
      recurrentScale: preset.recurrentScale,
      activation: preset.activation,
      seed: preset.seed,
    })
    applyRnnExample(preset)
  }

  return (
    <>
      <div className="card">
        <h3>What is an RNN?</h3>
        <div className="hint">
          A recurrent net reads a <b>sequence</b> one step at a time, carrying a hidden state hₜ
          forward: <span style={{ fontFamily: 'var(--mono)' }}>hₜ = tanh(Wₓₕ·xₜ + Wₕₕ·hₜ₋₁ + bₕ)</span>.
          The <b>same</b> weights are reused at every step. Unrolled over time it becomes the graph on
          the right — and training it (BPTT) means back-propagating through every step, multiplying by
          Wₕₕ each time. That repeated multiply is exactly why RNN gradients explode or vanish.
        </div>
      </div>

      <div className="card">
        <h3>Examples</h3>
        {EXAMPLES_RNN.map((ex) => (
          <button
            key={ex.key}
            className={`btn example-btn ${activeExample?.key === ex.key ? 'active' : ''}`}
            disabled={fastRunning}
            onClick={() => onExample(ex)}
            title={ex.summary}
          >
            <b>{ex.name}</b>
            <span>{ex.summary}</span>
          </button>
        ))}
      </div>

      <div className="card">
        <h3>RNN</h3>
        <div className="field">
          <label>
            Sequence length T: <span style={{ fontFamily: 'var(--mono)' }}>{draft.seqLen}</span>
          </label>
          <input
            type="range"
            min={2}
            max={12}
            step={1}
            value={draft.seqLen}
            onChange={(e) => setDraft({ ...draft, seqLen: Number(e.target.value) })}
          />
          <div className="hint">More steps = more W_hh multiplies on the way back.</div>
        </div>
        <div className="field">
          <label>
            Hidden size H: <span style={{ fontFamily: 'var(--mono)' }}>{draft.hidden}</span>
          </label>
          <input
            type="range"
            min={1}
            max={4}
            step={1}
            value={draft.hidden}
            onChange={(e) => setDraft({ ...draft, hidden: Number(e.target.value) })}
          />
          <div className="hint">H = 1 is the clearest: W_hh is a single number, gradient ∝ w_hh^(T−t).</div>
        </div>
        <div className="field">
          <label>
            Recurrent weight scale:{' '}
            <span style={{ fontFamily: 'var(--mono)' }}>{draft.recurrentScale.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0.2}
            max={2.5}
            step={0.05}
            value={draft.recurrentScale}
            onChange={(e) => setDraft({ ...draft, recurrentScale: Number(e.target.value) })}
          />
          <div className="hint">‖W_hh‖ &gt; 1 → exploding through time; &lt; 1 → vanishing.</div>
        </div>
        <div className="field">
          <label>Recurrent activation</label>
          <select
            value={draft.activation}
            onChange={(e) => setDraft({ ...draft, activation: e.target.value as RnnDraft['activation'] })}
          >
            <option value="tanh">Tanh (vanilla)</option>
            <option value="linear">Linear (pure W_hh effect)</option>
            <option value="relu">ReLU</option>
          </select>
          <div className="hint">
            tanh’s bounded output damps exploding; linear isolates the W_hh multiply so it shows
            cleanly.
          </div>
        </div>
        <div className="field">
          <label>Init seed</label>
          <div className="row">
            <input
              type="number"
              value={draft.seed}
              style={{ width: 90 }}
              onChange={(e) => setDraft({ ...draft, seed: Math.round(Number(e.target.value)) || 0 })}
            />
            <button
              className="btn icon"
              title="Random seed"
              onClick={() => setDraft({ ...draft, seed: Math.floor(Math.random() * 10000) })}
            >
              🎲
            </button>
          </div>
        </div>
        <button className="btn primary" disabled={fastRunning} onClick={() => apply(draft)}>
          Apply &amp; rebuild RNN
        </button>
      </div>
    </>
  )
}

// ---------------------------------------------------------------------------
// Training controls (shared)
// ---------------------------------------------------------------------------

function TrainControls() {
  const lr = useAppStore((s) => s.lr)
  const setLr = useAppStore((s) => s.setLr)
  const trainOneAnimated = useAppStore((s) => s.trainOneAnimated)
  const trainOne = useAppStore((s) => s.trainOne)
  const trainFast = useAppStore((s) => s.trainFast)
  const stopFast = useAppStore((s) => s.stopFast)
  const resetWeights = useAppStore((s) => s.resetWeights)
  const fastRunning = useAppStore((s) => s.training.fastRunning)
  const diverged = useAppStore((s) => s.training.diverged)
  const playing = useAppStore((s) => s.playback.playing)
  const family = useAppStore((s) => s.family)

  const busy = fastRunning || playing

  return (
    <div className="card">
      <h3>Train ({family === 'rnn' ? 'BPTT, single sequence' : 'single-sample SGD'})</h3>
      <div className="field">
        <label>
          Learning rate: <span style={{ fontFamily: 'var(--mono)' }}>{formatNum(lr)}</span>
        </label>
        <input
          type="range"
          min={-2.3}
          max={0}
          step={0.01}
          value={Math.log10(lr)}
          onChange={(e) => setLr(Number((10 ** Number(e.target.value)).toPrecision(2)))}
        />
      </div>
      <div className="row" style={{ marginBottom: 7 }}>
        <button className="btn primary" disabled={busy || diverged} onClick={trainOneAnimated}>
          ▶ Train 1 step (animated)
        </button>
      </div>
      <div className="row">
        <button className="btn" disabled={busy || diverged} onClick={trainOne}>
          Train 1 step
        </button>
        {fastRunning ? (
          <button className="btn danger" onClick={stopFast}>
            ⏹ Stop
          </button>
        ) : (
          <button className="btn" disabled={busy || diverged} onClick={() => void trainFast(200)}>
            Train ×200 fast
          </button>
        )}
        <button className="btn" disabled={fastRunning} onClick={resetWeights}>
          Reset weights
        </button>
      </div>
    </div>
  )
}
