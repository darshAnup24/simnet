import React from 'react'

const QUOTES = [
  {
    quote:
      'SimNet learns per-instruction latency from gem5 traces and uses those predictions to estimate IPC.',
    initials: 'PL',
    source: 'Pipeline overview',
    role: 'Model + simulator',
  },
  {
    quote:
      'Benchmark results on this page are re-evaluations of the bundled .ipc files, not new gem5 runs.',
    initials: 'BE',
    source: 'Benchmark explorer',
    role: 'Bundled repository results',
  },
  {
    quote:
      'Live simulation loads a TorchScript latency model and a real instruction trace.',
    initials: 'LS',
    source: 'Live simulation',
    role: 'Local model + trace artifacts',
  },
]

export default function Testimonials() {
  return (
    <section className="band testimonials" aria-labelledby="testimonials-title">
      <div className="shell shell-pad">
        <header className="section-head">
          <p className="eyebrow">Evidence</p>
          <h2 id="testimonials-title" className="section-title">
            What the repository artifacts show.
          </h2>
          <p className="section-intro">
            A quick look at the model pipeline, bundled benchmark results and live simulation.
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
