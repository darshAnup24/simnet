import React from 'react'

export default function About() {
  return (
    <section id="about" className="band about" aria-labelledby="about-title">
      <div className="shell shell-pad">
        <p className="eyebrow">About</p>
        <h2 id="about-title" className="about-title">
          A learned timing model for the whole program.
        </h2>
        <p className="about-lead">
          Cycle-accurate simulators track every dependency one event at a time. SimNet replaces
          that serial timing loop with a learned instruction-latency predictor, then advances
          many out-of-order ROB and store-queue state machines in parallel.
        </p>
        <div className="about-cols">
          <p>
            SimNet learns per-instruction latency from gem5 traces. For each instruction, the
            predictor estimates fetch, execution and store latency from static instruction
            properties and the dynamic processor state around it, then a GPU-parallel simulator
            uses those predictions to estimate IPC.
          </p>
          <p>
            This page is an artifact-level view of the work: results computed from the bundled{' '}
            <code>.ipc</code> files, a real trace sample, and checkpoints from the published
            SimNet paper. The benchmark numbers are re-evaluations from repository artifacts,
            not new gem5 runs.
          </p>
        </div>
      </div>
    </section>
  )
}
