import React from 'react'
import { ArrowUpRight } from 'lucide-react'

export default function Hero() {
  return (
    <section className="band band--ruled hero" aria-labelledby="hero-title">
      <div className="shell shell-pad">
        <h1 className="hero-title" id="hero-title">
          <span>Predict performance</span>
          <span>without cycle-accurate</span>
          <span>simulation.</span>
        </h1>

        <div className="hero-row">
          <p className="hero-intro">
            SimNet learns per-instruction latency from gem5 traces, then runs a GPU-accelerated
            parallel simulator to estimate IPC. Every number below is computed from the real{' '}
            <code>.ipc</code> result files in this repository.
          </p>
          <div className="hero-actions">
            <a className="btn btn-primary" href="#live">
              Run live simulation
              <ArrowUpRight size={15} aria-hidden="true" />
            </a>
            <a className="btn btn-secondary" href="#benchmarks">
              Explore benchmarks
            </a>
          </div>
        </div>

        <p className="hero-trust">
          Backed by the published SimNet paper · live models run on a real TorchScript backend
        </p>
      </div>
    </section>
  )
}
