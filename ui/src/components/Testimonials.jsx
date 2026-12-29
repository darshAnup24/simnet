import React from 'react'

const QUOTES = [
  {
    quote:
      'SimNet replaces the timing model of a cycle-accurate simulator with a learned instruction-latency predictor.',
    initials: 'SP',
    source: 'SimNet paper abstract',
    role: 'Published evaluation · ACM POMACS 2022',
  },
  {
    quote:
      'The original controlled evaluation reports an average simulation error of 5.6% for the residual-block model (RB7) and 10% for the compact CNN (C3) against gem5 across 25 SPEC CPU2017 benchmarks.',
    initials: 'PE',
    source: 'Published evaluation',
    role: 'Li et al. · DOI 10.1145/3530891',
  },
  {
    quote:
      'Every number on this page is computed from the real .ipc result files in this repository.',
    initials: 'AE',
    source: 'This page, hero introduction',
    role: 'Artifact view · bundled repository results',
  },
]

export default function Testimonials() {
  return (
    <section className="band testimonials" aria-labelledby="testimonials-title">
      <div className="shell shell-pad">
        <header className="section-head">
          <p className="eyebrow">Sources</p>
          <h2 id="testimonials-title" className="section-title">
            What the paper and artifacts actually say.
          </h2>
          <p className="section-intro">
            No invented customers or endorsements — just source-attributed statements from the
            published work and the data shipped with this page.
          </p>
        </header>

        <div className="testimonial-list">
          {QUOTES.map((item) => (
            <figure className="testimonial" key={item.source + item.role}>
              <figcaption className="testimonial-meta">
                <span className="avatar" aria-hidden="true">
                  {item.initials}
                </span>
                <span className="testimonial-author">
                  <strong>{item.source}</strong>
                  <span>{item.role}</span>
                </span>
              </figcaption>
              <blockquote>
                <span className="quote-mark" aria-hidden="true">
                  “
                </span>
                {item.quote}
                <span className="quote-mark quote-mark--close" aria-hidden="true">
                  ”
                </span>
              </blockquote>
            </figure>
          ))}
        </div>
      </div>
    </section>
  )
}
