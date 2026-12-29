import React from 'react'
import { ModelIllustration } from './Art.jsx'
import BenchmarkExplorer from './BenchmarkExplorer.jsx'
import AccuracyPanel from './AccuracyPanel.jsx'

export function Benefits({ data }) {
  const items = [
    {
      value: data.summary.benchmarks,
      label: 'SPEC benchmarks',
      sub: '17 workloads',
      title: 'Measured across a real benchmark suite.',
      body: 'Every benchmark is re-evaluated from bundled gem5 and simulator results, with CPI series downsampled to 200 buckets.',
    },
    {
      value: data.summary.resultFiles,
      label: 'Simulation runs',
      sub: 'true + 4 ML models',
      title: 'Ground truth and four learned models.',
      body: 'CNN3, CNN7, CNN8 and E1DNet are compared against the gem5 reference on the same workloads.',
    },
    {
      value: `${(data.summary.totalLoc / 1000).toFixed(1)}k`,
      label: 'Lines of code',
      sub: `${data.summary.filesScanned} source files`,
      title: 'From preprocessing to CUDA kernels.',
      body: 'The pipeline covers trace capture, feature construction, training, conversion, simulation and analysis tooling.',
    },
    {
      value: '10k',
      label: 'IPC samples / run',
      sub: '1.15M+ points total',
      title: 'Trace shape, not just an average.',
      body: 'Every run carries 10,000 CPI samples, so phase changes and transient behavior are compared point by point.',
    },
  ]

  return (
    <>
      <section id="benchmarks" className="band benefits" aria-labelledby="benefits-title">
        <div className="shell shell-pad">
          <header className="section-head">
            <p className="eyebrow">Why it holds up</p>
            <h2 id="benefits-title" className="section-title">
              Four reasons the numbers are worth reading.
            </h2>
            <p className="section-intro">
              The artifact study does not re-run gem5. It reads the real <code>.ipc</code> result
              files in this repository and compares each model against the bundled ground truth.
            </p>
          </header>

          <div className="benefit-list">
            {items.map((item) => (
              <article className="benefit-item" key={item.label}>
                <div className="benefit-num" aria-hidden="true">
                  {item.value}
                </div>
                <div className="benefit-copy">
                  <div className="benefit-meta">
                    <span>{item.label}</span>
                    <span>{item.sub}</span>
                  </div>
                  <h3>{item.title}</h3>
                  <p>{item.body}</p>
                </div>
              </article>
            ))}
          </div>

          <figure className="bleed benefit-art">
            <ModelIllustration />
            <figcaption className="art-caption">
              Each out-of-order state machine keeps its own context and clock state while latency
              prediction is batched.
            </figcaption>
          </figure>

          <div className="subsection">
            <div className="subsection-head">
              <p className="eyebrow">Benchmark explorer</p>
              <h3>IPC predicted across SPEC CPU</h3>
            </div>
            <BenchmarkExplorer data={data} />
          </div>

          <div id="accuracy" className="subsection accuracy-block">
            <div className="subsection-head">
              <p className="eyebrow">Model comparison</p>
              <h3>Prediction error across all benchmarks</h3>
              <p className="section-intro">
                Average mean absolute percentage error over the 17 benchmarks in the bundled
                artifact set. Lower is better.
              </p>
            </div>
            <AccuracyPanel data={data} />
          </div>
        </div>
      </section>
    </>
  )
}
