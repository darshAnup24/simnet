import React, { useEffect, useRef, useState } from 'react'
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from 'recharts'
import { Database, CheckCircle2, Play, Loader2, RefreshCw, Activity } from 'lucide-react'
import { CHART, tooltipStyle, tooltipLabelStyle } from '../chartTheme.js'

const API = `http://${typeof window !== 'undefined' ? window.location.hostname : 'localhost'}:8899`

const LIVE_STAGES = [
  'Reading real trace + building 111-instruction context',
  'Running the TorchScript CNN latency predictor',
  'Simulating ROB / fetch / retire pipeline',
  'Collecting IPC and latency statistics',
]

export default function LiveSim() {
  const [model, setModel] = useState('E1DNet')
  const [instructions, setInstructions] = useState(600)
  const [robSize, setRobSize] = useState(94)
  const [fetchWidth, setFetchWidth] = useState(3)
  const [retireWidth, setRetireWidth] = useState(8)
  const [running, setRunning] = useState(false)
  const [stage, setStage] = useState(-1)
  const [result, setResult] = useState(null)
  const [resultConfig, setResultConfig] = useState(null)
  const [previousRun, setPreviousRun] = useState(null)
  const [error, setError] = useState(null)
  const [meta, setMeta] = useState(null)
  const initialRunStarted = useRef(false)

  useEffect(() => {
    fetch(`${API}/api/models`)
      .then((r) => r.json())
      .then(setMeta)
      .catch(() => {})
    if (!initialRunStarted.current) {
      initialRunStarted.current = true
      run()
    }
  }, [])

  async function run() {
    const config = {
      model,
      instructions,
      rob_size: robSize,
      fetch_width: fetchWidth,
      retire_width: retireWidth,
    }
    setRunning(true)
    setError(null)
    setStage(0)
    let s = 0
    const iv = setInterval(() => {
      s = Math.min(s + 1, LIVE_STAGES.length - 1)
      setStage(s)
    }, 500)
    try {
      const res = await fetch(`${API}/api/simulate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
      })
      const payload = await res.json()
      if (!res.ok || payload.error) throw new Error(payload.error || 'Simulation failed')
      if (
        !Array.isArray(payload.comparisons) ||
        !payload.errorMetrics ||
        !payload.simulationErrorMetrics
      ) {
        throw new Error('The simulation service is outdated. Restart it to load prediction comparisons.')
      }
      if (result && resultConfig) setPreviousRun({ result, config: resultConfig })
      setResult(payload)
      setResultConfig(config)
      setStage(LIVE_STAGES.length)
    } catch (e) {
      setError(String(e.message || e))
    } finally {
      clearInterval(iv)
      setRunning(false)
    }
  }

  const modelList = Array.isArray(meta?.models)
    ? meta.models.map((m) => m.id)
    : ['CNN3_F', 'CNN5_F', 'CNN7_F', 'E1DNet']
  const comparison = previousRun && result
    ? [
        { label: 'IPC', value: result.ipc - previousRun.result.ipc, unit: '' },
        { label: 'Average latency', value: result.avgLatency - previousRun.result.avgLatency, unit: ' cyc' },
        { label: 'Total cycles', value: result.totalCycles - previousRun.result.totalCycles, unit: ' cyc' },
      ]
    : null
  const comparisonCsv = result
    ? [
        'instruction,predicted_cycles,real_cycles,error_cycles,absolute_error_percent,simulation_cycles',
        ...result.comparisons.map((row) =>
          [
            row.id,
            row.predictedLatency,
            row.actualLatency,
            row.errorCycles,
            row.absoluteErrorPct ?? '',
            row.simulationLatency,
          ].join(','),
        ),
      ].join('\n')
    : ''

  return (
    <div className="livesim">
      <div className="livesim-controls">
        <div className="control">
          <label htmlFor="live-model">Latency model</label>
          <select
            id="live-model"
            value={model}
            onChange={(e) => setModel(e.target.value)}
            disabled={running}
          >
            {modelList.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>
        <div className="control">
          <label htmlFor="live-instructions">
            Instructions <b>{instructions}</b>
          </label>
          <input
            id="live-instructions"
            type="range"
            min="60"
            max="1000"
            step="20"
            value={instructions}
            onChange={(e) => setInstructions(+e.target.value)}
            disabled={running}
          />
        </div>
        <div className="control">
          <label htmlFor="live-rob">
            ROB size <b>{robSize}</b>
          </label>
          <input
            id="live-rob"
            type="range"
            min="16"
            max="94"
            step="2"
            value={robSize}
            onChange={(e) => setRobSize(+e.target.value)}
            disabled={running}
          />
        </div>
        <div className="control">
          <label htmlFor="live-fetch">
            Fetch width <b>{fetchWidth}</b>
          </label>
          <input
            id="live-fetch"
            type="range"
            min="1"
            max="8"
            step="1"
            value={fetchWidth}
            onChange={(e) => setFetchWidth(+e.target.value)}
            disabled={running}
          />
        </div>
        <div className="control">
          <label htmlFor="live-retire">
            Retire width <b>{retireWidth}</b>
          </label>
          <input
            id="live-retire"
            type="range"
            min="1"
            max="8"
            step="1"
            value={retireWidth}
            onChange={(e) => setRetireWidth(+e.target.value)}
            disabled={running}
          />
        </div>
        <button type="button" className="btn btn-primary run-btn" onClick={run} disabled={running}>
          {running ? (
            <>
              <Loader2 size={16} className="spin" aria-hidden="true" /> Running…
            </>
          ) : (
            <>
              <Play size={16} aria-hidden="true" /> Run simulation
            </>
          )}
        </button>
      </div>

      {meta?.trace && (
        <div className="live-source">
          <Database size={13} aria-hidden="true" /> live input: <code>{meta.trace.name}</code>
          <span>
            · {meta.trace.instructions.toLocaleString()} instructions · {meta.trace.features}{' '}
            features
          </span>
        </div>
      )}

      {running && (
        <div className="stage-progress" aria-live="polite">
          {LIVE_STAGES.map((label, i) => (
            <div
              className={`prog-step ${i < stage ? 'done' : i === stage ? 'active' : ''}`}
              key={label}
            >
              <span className="prog-dot">
                {i < stage ? (
                  <CheckCircle2 size={13} aria-hidden="true" />
                ) : i === stage ? (
                  <Loader2 size={13} className="spin" aria-hidden="true" />
                ) : (
                  i + 1
                )}
              </span>
              {label}
            </div>
          ))}
        </div>
      )}

      {error && (
        <div className="live-error" role="alert">
          {error} — check that the simulation service is running, then try again.
        </div>
      )}

      {result && (
        <div className="live-results">
          {comparison && (
            <section className="run-comparison" aria-labelledby="run-comparison-title">
              <div className="comparison-heading">
                <h4 id="run-comparison-title">Compared with previous run</h4>
                <span>Change in result</span>
              </div>
              <div className="comparison-configs">
                <p>
                  <span>Previous</span>
                  <b>{previousRun.config.model} · {previousRun.config.instructions} instructions</b>
                </p>
                <p>
                  <span>Current</span>
                  <b>{resultConfig.model} · {resultConfig.instructions} instructions</b>
                </p>
              </div>
              <dl className="comparison-metrics">
                {comparison.map((metric) => (
                  <div key={metric.label}>
                    <dt>{metric.label}</dt>
                    <dd>
                      {metric.value > 0 ? '+' : ''}
                      {metric.value.toFixed(2)}
                      {metric.unit}
                    </dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
          <div className="live-hero">
            <div className="ipc-block">
              <div className="ipc-label">Estimated IPC</div>
              <div className="ipc-value">{result.ipc.toFixed(2)}</div>
              <div className="ipc-sub">
                {result.instructions} instructions · {result.totalCycles} cycles
              </div>
            </div>
            <div className="live-mini-stats">
              <div>
                <span>Avg latency</span>
                <b>{result.avgLatency} cyc</b>
              </div>
              <div>
                <span>p50 / p95</span>
                <b>
                  {result.p50Latency} / {result.p95Latency} cyc
                </b>
              </div>
              <div>
                <span>Model inference</span>
                <b>{result.timing.inferenceMs} ms</b>
              </div>
              <div>
                <span>ROB / fetch / retire</span>
                <b>
                  {result.rob.size} / {result.rob.fetchWidth} / {result.rob.retireWidth}
                </b>
              </div>
            </div>
          </div>

          <section className="latency-errors" aria-labelledby="latency-errors-title">
            <div className="latency-errors-head">
              <div>
                <h4 id="latency-errors-title">Prediction error against the real trace</h4>
                <p>Raw model outputs are compared before rounding and the simulator's 6-cycle floor.</p>
              </div>
              <a
                className="comparison-download"
                href={`data:text/csv;charset=utf-8,${encodeURIComponent(comparisonCsv)}`}
                download="simnet-live-comparison.csv"
              >
                Download all {result.comparisons.length} rows
              </a>
            </div>
            <dl className="error-metrics">
              <div>
                <dt>Mean absolute error</dt>
                <dd>{result.errorMetrics.maeCycles} cyc</dd>
              </div>
              <div>
                <dt>Root mean squared error</dt>
                <dd>{result.errorMetrics.rmseCycles} cyc</dd>
              </div>
              <div>
                <dt>Mean absolute percentage error</dt>
                <dd>{result.errorMetrics.mapePct ?? '—'}{result.errorMetrics.mapePct == null ? '' : '%'}</dd>
              </div>
              <div>
                <dt>Within ±1 cycle</dt>
                <dd>{result.errorMetrics.withinOneCyclePct}%</dd>
              </div>
            </dl>
            <div className="simulation-error-summary">
              <h5>After rounding and applying the simulator's 6-cycle floor</h5>
              <dl className="error-metrics">
                <div>
                  <dt>Mean absolute error</dt>
                  <dd>{result.simulationErrorMetrics.maeCycles} cyc</dd>
                </div>
                <div>
                  <dt>Root mean squared error</dt>
                  <dd>{result.simulationErrorMetrics.rmseCycles} cyc</dd>
                </div>
                <div>
                  <dt>Mean absolute percentage error</dt>
                  <dd>{result.simulationErrorMetrics.mapePct ?? '—'}{result.simulationErrorMetrics.mapePct == null ? '' : '%'}</dd>
                </div>
                <div>
                  <dt>Within ±1 cycle</dt>
                  <dd>{result.simulationErrorMetrics.withinOneCyclePct}%</dd>
                </div>
              </dl>
            </div>
          </section>

          <div className="live-charts">
            <div className="mini-chart">
              <div className="mini-chart-head">
                <span>Predicted vs. real completion latency</span>
                <span className="muted">cycles per instruction</span>
              </div>
              <ResponsiveContainer width="100%" height={190}>
                <LineChart
                  data={result.timeline}
                  margin={{ top: 8, right: 10, left: -18, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
                  <XAxis
                    dataKey="id"
                    stroke={CHART.axis}
                    tick={{ fontSize: 10, fill: CHART.tick }}
                    minTickGap={24}
                  />
                  <YAxis stroke={CHART.axis} tick={{ fontSize: 10, fill: CHART.tick }} />
                  <Tooltip contentStyle={tooltipStyle} labelStyle={tooltipLabelStyle} />
                  <Legend />
                  <Line
                    type="monotone"
                    name="Predicted"
                    dataKey="predictedLatency"
                    stroke="#141412"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    name="Real trace"
                    dataKey="actualLatency"
                    stroke="#c8102e"
                    strokeWidth={1.6}
                    dot={false}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div className="mini-chart">
              <div className="mini-chart-head">
                <span>Latency distribution</span>
                <span className="muted">predicted cycles</span>
              </div>
              <ResponsiveContainer width="100%" height={190}>
                <BarChart
                  data={result.histogram}
                  margin={{ top: 8, right: 10, left: -18, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} vertical={false} />
                  <XAxis
                    dataKey="bin"
                    stroke={CHART.axis}
                    tick={{ fontSize: 9, fill: CHART.tick }}
                    interval={1}
                    minTickGap={14}
                  />
                  <YAxis stroke={CHART.axis} tick={{ fontSize: 10, fill: CHART.tick }} />
                  <Tooltip contentStyle={tooltipStyle} labelStyle={tooltipLabelStyle} />
                  <Bar dataKey="count" fill="#5d5a52" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <details className="instruction-comparison" open>
            <summary>
              Per-instruction prediction vs. real latency
              <span>{result.comparisons.length} instructions</span>
            </summary>
            <div className="comparison-table-scroll" role="region" aria-label="Per-instruction latency comparison" tabIndex={0}>
              <table>
                <thead>
                  <tr>
                    <th scope="col">Instruction</th>
                    <th scope="col">Predicted</th>
                    <th scope="col">Real</th>
                    <th scope="col">Error</th>
                    <th scope="col">Abs. error</th>
                    <th scope="col">Used in simulation</th>
                  </tr>
                </thead>
                <tbody>
                  {result.comparisons.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">#{row.id}</th>
                      <td>{row.predictedLatency.toFixed(2)} cyc</td>
                      <td>{row.actualLatency.toFixed(2)} cyc</td>
                      <td className={row.errorCycles > 0 ? 'error-positive' : row.errorCycles < 0 ? 'error-negative' : ''}>
                        {row.errorCycles > 0 ? '+' : ''}{row.errorCycles.toFixed(2)} cyc
                      </td>
                      <td>{row.absoluteErrorPct == null ? '—' : `${row.absoluteErrorPct.toFixed(2)}%`}</td>
                      <td>{row.simulationLatency.toFixed(2)} cyc</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>

          <div className="retire-log">
            <div className="retire-head">
              <Activity size={13} aria-hidden="true" /> first retirements (live ROB trace)
            </div>
            <div className="retire-chips">
              {result.firstRetires.slice(0, 16).map((r) => (
                <span className="retire-chip" key={r.id}>
                  #{r.id} <b>@cyc {r.cycle}</b> <i>{r.latency.toFixed(1)}c</i>
                </span>
              ))}
            </div>
          </div>

          <div className="live-foot">
            Ran live: context {result.timing.contextMs}ms · inference{' '}
            {result.timing.inferenceMs}ms · simulation {result.timing.simulationMs}ms · raw model
            range [{result.rawMin}, {result.rawMax}] · minimum completion latency 6 cyc ·
            <button type="button" className="rerun" onClick={run}>
              <RefreshCw size={12} aria-hidden="true" /> run again
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
