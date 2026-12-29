import React from 'react'
import { Play } from 'lucide-react'
import LiveSim from './LiveSim.jsx'

export default function Waitlist() {
  return (
    <section id="live" className="band waitlist" aria-labelledby="live-title">
      <div className="shell shell-pad">
        <header className="subsection-head">
          <p className="eyebrow">
            <Play size={11} aria-hidden="true" /> Run it yourself
          </p>
          <h3 id="live-title">Live simulation on a real trace</h3>
          <p className="section-intro">
            This section calls a local Python backend that loads a real TorchScript latency model
            and the real <code>557.xz_r.qq100m.tr.bin</code> trace, predicts every instruction's
            completion latency, compares each prediction with the trace's real latency, then
            simulates an out-of-order ROB. See the error metrics and per-instruction comparison
            below.
          </p>
        </header>
        <LiveSim />
      </div>
    </section>
  )
}
