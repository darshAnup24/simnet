import React, { useEffect, useState } from 'react'
import { ArrowRight, ArrowUpRight, Menu, X } from 'lucide-react'

export function Announcement() {
  return (
    <div className="announcement-band">
      <div className="shell announcement-shell">
        <a className="announcement" href="#faq">
          <span className="announcement-badge">New</span>
          <span className="announcement-text">
            Schema v1 is live
            <span className="announcement-extra"> — parity and model checks enforced</span>
          </span>
          <span className="announcement-link">
            What changed
            <ArrowRight size={12} aria-hidden="true" />
          </span>
        </a>
      </div>
    </div>
  )
}

export function SiteHeader() {
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (!open) return undefined
    function onKeyDown(event) {
      if (event.key === 'Escape') setOpen(false)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [open])

  const close = () => setOpen(false)

  return (
    <div className="shell header-shell">
      <header className="site-header">
        <a className="brand" href="#top" aria-label="SimNet home" onClick={close}>
          <span className="brand-mark" aria-hidden="true" />
          SimNet
        </a>

        <button
          type="button"
          className="menu-toggle"
          aria-expanded={open}
          aria-controls="header-menu"
          onClick={() => setOpen((value) => !value)}
        >
          {open ? <X size={14} aria-hidden="true" /> : <Menu size={14} aria-hidden="true" />}
          {open ? 'Close' : 'Menu'}
        </button>

        <div id="header-menu" className={`header-menu${open ? ' is-open' : ''}`}>
          <nav className="primary-nav" aria-label="Primary">
            <a href="#pipeline" onClick={close}>Pipeline</a>
            <a href="#benchmarks" onClick={close}>Benchmarks</a>
            <a href="#live" onClick={close}>Live run</a>
            <a href="#accuracy" onClick={close}>Accuracy</a>
          </nav>
          <div className="header-actions">
            <a className="text-action" href="#trace" onClick={close}>Trace data</a>
            <a className="btn btn-primary btn-sm" href="#live" onClick={close}>
              Run live
              <ArrowUpRight size={13} aria-hidden="true" />
            </a>
          </div>
        </div>
      </header>
    </div>
  )
}
