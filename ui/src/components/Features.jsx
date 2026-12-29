import React from 'react'
import { Database, FileCode2, Brain, Binary, Cpu, Gauge, CheckCircle2 } from 'lucide-react'
import { TraceIllustration } from './Art.jsx'

const STAGES = [
  {
    icon: Database,
    name: 'Trace capture',
    dir: 'gem5',
    desc: 'Modified gem5 emits full instruction + store-queue traces for each benchmark workload.',
    artifact: '554.roms_r.qq100m.tr / .tra',
  },
  {
    icon: FileCode2,
    name: 'Preprocess',
    dir: 'dp/',
    desc: 'Dedup, build context, scale, convert to mmap/npy tensors.',
    artifact: 'buildQ · 1_unique.py · 2_Q-to-mmap.py',
  },
  {
    icon: Brain,
    name: 'Train model',
    dir: 'ml/',
    desc: 'CNN3/CNN7/CNN8/E1DNet latency predictors, DDP multi-GPU.',
    artifact: 'train_qq_ddp_mul.py · best .pt',
  },
  {
    icon: Binary,
    name: 'Convert',
    dir: 'ml/convert.py',
    desc: 'Export PyTorch checkpoint to TorchScript / libtorch.',
    artifact: 'converted_models/1.pt.pt',
  },
  {
    icon: Cpu,
    name: 'Simulate',
    dir: 'sim/ · sim_qq_GPU/',
    desc: 'Parallel ROB + store-queue simulation with ML latencies.',
    artifact: 'simulator_qq · libtorch_simulator',
  },
  {
    icon: Gauge,
    name: 'Analyze',
    dir: 'an/',
    desc: 'IPC curves, CPI stacks, error vs ground truth.',
    artifact: '115 .ipc result files',
  },
]

export default function Features() {
  const [lead, ...rest] = STAGES

  return (
    <section id="pipeline" className="band features" aria-labelledby="features-title">
      <div className="shell shell-pad">
        <header className="section-head">
          <p className="eyebrow">The system</p>
          <h2 id="features-title" className="section-title">
            How SimNet works
          </h2>
          <p className="section-intro">
            Six stages take a program from gem5 trace to predicted IPC. Each stage is scripted
            and inspectable, from preprocessing through model conversion to CPU and GPU
            simulation.
          </p>
        </header>

        <article className="feature-lead">
          <div className="feature-lead-copy">
            <div className="feature-lead-top">
              <span className="feature-icon" aria-hidden="true">
                <lead.icon size={18} />
              </span>
              <span className="feature-num">01</span>
            </div>
            <h3>{lead.name}</h3>
            <p className="feature-dir">
              <code>{lead.dir}</code>
            </p>
            <p className="feature-desc">{lead.desc}</p>
            <p className="feature-artifact">
              <CheckCircle2 size={12} aria-hidden="true" />
              {lead.artifact}
            </p>
          </div>
          <figure className="bleed feature-lead-art">
            <TraceIllustration />
            <figcaption className="art-caption">
              A real trace sample flows into the reorder buffer and store queue.
            </figcaption>
          </figure>
        </article>

        <div className="feature-grid">
          {rest.map((stage, index) => {
            const Icon = stage.icon
            return (
              <article className="feature-card" key={stage.name}>
                <div className="feature-card-top">
                  <span className="feature-icon" aria-hidden="true">
                    <Icon size={16} />
                  </span>
                  <span className="feature-num">{String(index + 2).padStart(2, '0')}</span>
                </div>
                <h3>{stage.name}</h3>
                <p className="feature-dir">
                  <code>{stage.dir}</code>
                </p>
                <p className="feature-desc">{stage.desc}</p>
                <p className="feature-artifact">
                  <CheckCircle2 size={12} aria-hidden="true" />
                  {stage.artifact}
                </p>
              </article>
            )
          })}
        </div>
      </div>
    </section>
  )
}
