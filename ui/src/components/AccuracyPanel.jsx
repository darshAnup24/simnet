import React, { useMemo } from 'react'
import {
  BarChart, Bar, Cell, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import { MODEL_COLORS, CHART, tooltipStyle, tooltipLabelStyle } from '../chartTheme.js'

export default function AccuracyPanel({ data }) {
  const mapeLeaderboard = useMemo(() => {
    const agg = {}
    for (const bench of data.benchList) {
      const st = data.benchmarks[bench].stats
      for (const m of ['CNN3', 'CNN7', 'CNN8', 'E1DNet']) {
        if (st[m]?.mape != null) {
          agg[m] = agg[m] || { sum: 0, n: 0 }
          agg[m].sum += st[m].mape
          agg[m].n += 1
        }
      }
    }
    return Object.entries(agg)
      .map(([model, v]) => ({ model, mape: +(v.sum / v.n).toFixed(1), benchmarks: v.n }))
      .sort((a, b2) => a.mape - b2.mape)
  }, [data])

  return (
    <div className="accuracy-wrap">
      <div className="chart-card">
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={mapeLeaderboard} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} vertical={false} />
            <XAxis dataKey="model" stroke={CHART.axis} tick={{ fontSize: 12, fill: CHART.tick }} />
            <YAxis stroke={CHART.axis} tick={{ fontSize: 11, fill: CHART.tick }} unit="%" />
            <Tooltip contentStyle={tooltipStyle} labelStyle={tooltipLabelStyle} />
            <Bar dataKey="mape" isAnimationActive={false}>
              {mapeLeaderboard.map((e) => (
                <Cell key={e.model} fill={MODEL_COLORS[e.model]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <div className="leaderboard">
        <h4>Average MAPE (lower is better)</h4>
        {mapeLeaderboard.map((e, i) => (
          <div className="lb-row" key={e.model}>
            <span className="lb-rank">{i + 1}</span>
            <span className="mc-dot" style={{ background: MODEL_COLORS[e.model] }} />
            <span className="lb-name">{e.model}</span>
            <span className="lb-score">{e.mape}%</span>
            <span className="lb-bench">{e.benchmarks} benchmarks</span>
          </div>
        ))}
        <p className="muted small">
          Computed by comparing each model's 10k-point IPC series against the gem5 ground-truth
          series for every benchmark.
        </p>
      </div>
    </div>
  )
}
