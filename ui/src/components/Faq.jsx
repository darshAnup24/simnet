import React from 'react'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import { CHART, tooltipStyle, tooltipLabelStyle } from '../chartTheme.js'

const FAQS = [
  {
    q: 'What does SimNet actually predict?',
    a: 'For every instruction it estimates fetch, execution and store latency from static instruction properties and the dynamic state of the processor, then uses those predictions to estimate IPC.',
  },
  {
    q: 'Does this page re-run gem5?',
    a: 'No. The numbers are an artifact-level re-evaluation of the bundled .ipc result files and checkpoints. No new gem5 run is claimed.',
  },
  {
    q: 'What happens when I run the live simulation?',
    a: 'The page calls a local Python backend on port 8899. It loads a real TorchScript latency model and the real 557.xz_r.qq100m.tr.bin trace, predicts every instruction, then simulates an out-of-order ROB.',
  },
  {
    q: 'Why is 557.xz_r excluded from pointwise summaries?',
    a: 'The repository contains multiple ground-truth files for that benchmark with different starting values. Its aggregate error is small, but the pairing mismatch distorts pointwise and correlation summaries.',
  },
  {
    q: 'Which models are compared here?',
    a: 'The benchmark explorer compares CNN3, CNN7, CNN8 and E1DNet against the gem5 ground truth. The accuracy view averages MAPE across the 17 bundled benchmarks.',
  },
  {
    q: 'How does the GPU simulator expose parallelism?',
    a: 'The trace is partitioned into independent sub-traces. Each has its own processor queue, memory write queue and clock state; inference is batched across sub-traces and the final clocks are summed.',
  },
]

function TraceArtifacts({ data }) {
  return (
    <div className="trace-block" id="trace">
      <header className="subsection-head">
        <p className="eyebrow">Artifacts behind the answers</p>
        <h3>Artifacts pulled straight from disk</h3>
        <p className="section-intro">
          The real trace feature means and the {data.realFiles.length} bundled result, model and
          trace files this page reads from.
        </p>
      </header>

      <div className="trace-grid">
        <div className="chart-card">
          <div className="chart-head">
            <div>
              <h3>{data.traceBin.meta.name}</h3>
              <span className="muted">
                {data.traceBin.meta.instructions.toLocaleString()} instructions ·{' '}
                {data.traceBin.meta.features} features ·{' '}
                {(data.traceBin.meta.bytes / 1024).toFixed(0)} KB
              </span>
            </div>
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart
              data={data.traceBin.colMeans.map((v, i) => ({ field: `f${i}`, mean: v }))}
              margin={{ top: 10, right: 16, left: -10, bottom: 0 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={CHART.grid} vertical={false} />
              <XAxis dataKey="field" stroke={CHART.axis} tick={{ fontSize: 11, fill: CHART.tick }} />
              <YAxis stroke={CHART.axis} tick={{ fontSize: 11, fill: CHART.tick }} />
              <Tooltip contentStyle={tooltipStyle} labelStyle={tooltipLabelStyle} />
              <Bar dataKey="mean" fill={CHART.bar} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
          <p className="chart-note">
            Mean value of each of the 10 per-instruction features parsed from the real{' '}
            <code>.bin</code> trace used by the GPU simulator.
          </p>
        </div>

        <div className="file-panel">
          <div className="file-panel-head">
            <h4>Bundled artifacts</h4>
            <span className="muted">{data.realFiles.length} real files</span>
          </div>
          <div className="file-list">
            {[...data.realFiles]
              .sort((a, b2) => {
                const rank = { trace: 0, model: 1, result: 2 }
                return rank[a.kind] - rank[b2.kind] || a.name.localeCompare(b2.name)
              })
              .map((f) => (
                <div className="file-row" key={f.kind + f.name}>
                  <span className={`file-kind ${f.kind}`}>{f.kind}</span>
                  <span className="file-name" title={f.name}>
                    {f.name}
                  </span>
                  <span className="file-size">{(f.bytes / 1024).toFixed(1)}K</span>
                </div>
              ))}
          </div>
        </div>
      </div>
    </div>
  )
}

export default function Faq({ data }) {
  return (
    <section id="faq" className="band faq" aria-labelledby="faq-title">
      <div className="shell shell-pad">
        <header className="section-head">
          <p className="eyebrow">Questions</p>
          <h2 id="faq-title" className="section-title">
            Frequently asked questions.
          </h2>
        </header>

        <div className="faq-grid">
          {FAQS.map((item) => (
            <article className="faq-item" key={item.q}>
              <h3>{item.q}</h3>
              <p>{item.a}</p>
            </article>
          ))}
        </div>

        <TraceArtifacts data={data} />
      </div>
    </section>
  )
}
