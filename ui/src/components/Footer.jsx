import React from 'react'
import { FileCode2 } from 'lucide-react'

export default function Footer({ data }) {
  const workMax = Math.max(...data.work.map((w) => w.loc))

  return (
    <footer className="site-footer band">
      <div className="shell shell-pad">
        <section id="work" className="work-block" aria-labelledby="work-title">
          <header className="subsection-head">
            <p className="eyebrow">
              <FileCode2 size={11} aria-hidden="true" /> Scope
            </p>
            <h3 id="work-title">What went into building this</h3>
          </header>
          <div className="work-grid">
            {data.work.map((w) => (
              <div className="work-row" key={w.area}>
                <div className="work-label">
                  <code>{w.area}</code>
                  <span>{w.files} files</span>
                </div>
                <div className="work-bar" aria-hidden="true">
                  <div style={{ width: `${(w.loc / workMax) * 100}%` }} />
                </div>
                <div className="work-loc">{w.loc.toLocaleString()} LOC</div>
              </div>
            ))}
          </div>
          <div className="work-total">
            <b>{data.summary.totalLoc.toLocaleString()}</b> lines across{' '}
            <b>{data.summary.filesScanned}</b> files — data processing, ML training, CUDA kernels,
            C++ simulators, and analysis tooling.
          </div>
        </section>

        <div className="footer-grid">
          <div className="footer-col">
            <h4>Explore</h4>
            <a href="#about">About</a>
            <a href="#pipeline">Pipeline</a>
            <a href="#benchmarks">Benchmarks</a>
            <a href="#live">Live run</a>
          </div>
          <div className="footer-col">
            <h4>Evidence</h4>
            <a href="#accuracy">Accuracy</a>
            <a href="#trace">Trace data</a>
            <a href="#work">Work scope</a>
            <a href="#faq">FAQ</a>
          </div>
        </div>

        <div className="footer-meta">
          <span>© SimNet · ML-based computer architecture simulator</span>
          <span>All charts generated from real repository artifacts</span>
        </div>

        <p className="footer-note">

        </p>
      </div>

      <div className="footer-wordmark" aria-hidden="true">
        SimNet
      </div>
    </footer>
  )
}
