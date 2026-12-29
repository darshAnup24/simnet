import React, { useMemo, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
} from 'recharts'
import { MODEL_COLORS, CHART, tooltipStyle, tooltipLabelStyle } from '../chartTheme.js'

const BENCHMARK_NOTES = [
  ['505.mcf_r', 'Finds low-cost routes through a network.'],
  ['507.cactuBSSN_r', 'Simulates gravity and black-hole spacetime.'],
  ['519.lbm_r', 'Models fluid flow.'],
  ['521.wrf_r', 'Models weather and the atmosphere.'],
  ['523.xalancbmk_r', 'Processes XML and applies document transformations.'],
]

export default function BenchmarkExplorer({ data }) {
  const benchList = data.benchList
  const [bench, setBench] = useState(benchList[0])
  const b = data.benchmarks[bench]

  const chartData = useMemo(() => {
    const models = Object.keys(b.series)
    const len = Math.max(...models.map((m) => b.series[m].length))
    return Array.from({ length: len }, (_, i) => {
      const row = { step: i }
      for (const m of models) if (b.series[m][i] != null) row[m] = b.series[m][i]
      return row
    })
  }, [b])

  const models = Object.keys(b.series)

  return (
    <div className="benchmark-explorer">
      <div className="benchmark-picker">
        <div className="bench-list" role="group" aria-label="Choose a benchmark">
          {benchList.map((name) => (
            <button
              key={name}
              type="button"
              className={name === bench ? 'active' : ''}
              aria-pressed={name === bench}
              onClick={() => setBench(name)}
            >
              {name}
            </button>
          ))}
        </div>
        <aside className="bench-notes" aria-label="A few benchmark descriptions">
          <h4>A few workloads</h4>
          <dl>
            {BENCHMARK_NOTES.filter(([name]) => benchList.includes(name)).map(([name, description]) => (
              <div key={name}>
                <dt>{name}</dt>
                <dd>{description}</dd>
              </div>
            ))}
          </dl>
        </aside>
      </div>

      <div className="chart-card">
        <div className="chart-head">
          <div>
            <h3>{bench}</h3>
            <span className="muted">
              {b.isa} trace · downsampled to 200 buckets · IPC over execution
            </span>
          </div>
          <div className="legend-dots" aria-hidden="true">
            {models.map((m) => (
              <span key={m}>
                <i style={{ background: MODEL_COLORS[m] }} />
                {m}
              </span>
            ))}
          </div>
        </div>
        <ResponsiveContainer width="100%" height={340}>
          <LineChart data={chartData} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} />
            <XAxis dataKey="step" stroke={CHART.axis} tick={{ fontSize: 11, fill: CHART.tick }} />
            <YAxis stroke={CHART.axis} tick={{ fontSize: 11, fill: CHART.tick }} />
            <Tooltip contentStyle={tooltipStyle} labelStyle={tooltipLabelStyle} />
            <Legend wrapperStyle={{ fontSize: 12, fontFamily: "'Host Grotesk', sans-serif" }} />
            {models.map((m) => (
              <Line
                key={m}
                type="monotone"
                dataKey={m}
                stroke={MODEL_COLORS[m]}
                strokeWidth={m === 'True' ? 2.4 : 1.6}
                dot={false}
                isAnimationActive={false}
                strokeDasharray={m === 'True' ? '0' : '4 3'}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="model-cards">
        {models.filter((m) => m !== 'True').map((m) => {
          const st = b.stats[m] || {}
          const mape = st.mape
          return (
            <div className="model-card" key={m}>
              <div className="mc-top">
                <span className="mc-dot" style={{ background: MODEL_COLORS[m] }} />
                {m}
              </div>
              <div className="mc-row">
                <span>Mean IPC</span>
                <b>{st.mean ?? '—'}</b>
              </div>
              <div className="mc-row">
                <span>Median IPC</span>
                <b>{st.median ?? '—'}</b>
              </div>
              <div className="mc-row">
                <span>MAPE vs ground truth</span>
                <b className={mape < 10 ? 'good' : mape < 20 ? 'warn' : 'bad'}>
                  {mape != null ? mape + '%' : '—'}
                </b>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}
