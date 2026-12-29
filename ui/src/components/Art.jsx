import React from 'react'

const TRACE_DOTS = (() => {
  const dots = []
  for (let row = 0; row < 21; row += 1) {
    for (let col = 0; col < 90; col += 1) {
      const x = 8 + col * 16
      const y = 8 + row * 16
      const nx = x / 1440
      const halo = Math.max(0, 1 - Math.hypot((x - 470) / 510, (y - 170) / 168))
      const wave = 0.5 + 0.5 * Math.sin(x * 0.013 + Math.sin(y * 0.032) * 2.1)
      const density = Math.max(0, 0.58 * halo + 0.42 * wave * (1 - nx * 0.32))
      const r = 0.35 + 3.9 * Math.pow(density, 1.55)
      dots.push({ x, y, r })
    }
  }
  return dots
})()

const ROB_CELLS = (() => {
  const cells = []
  for (let row = 0; row < 3; row += 1) {
    for (let col = 0; col < 10; col += 1) {
      cells.push({
        x: 523 + col * 40,
        y: 113 + row * 40,
        filled: (col + row * 2) % 7 < 2,
      })
    }
  }
  return cells
})()

const MODEL_DOTS = (() => {
  const dots = []
  for (let row = 0; row < 19; row += 1) {
    for (let col = 0; col < 90; col += 1) {
      const x = 8 + col * 16
      const y = 8 + row * 16
      const swell = 0.5 + 0.5 * Math.sin(x * 0.009 + y * 0.021 + 0.8)
      const focus = Math.max(0, 1 - Math.hypot((x - 1080) / 360, (y - 190) / 160))
      const density = Math.min(1, 0.28 + 0.42 * swell + 0.42 * focus)
      const r = 0.3 + 2.9 * Math.pow(density, 1.8)
      dots.push({ x, y, r, o: 0.22 + 0.48 * density })
    }
  }
  return dots
})()

const MODEL_LANES = (() => {
  const lanes = []
  for (let row = 0; row < 6; row += 1) {
    const cells = []
    const startX = 205 + row * 34
    const y = 60 + row * 38
    for (let col = 0; col < 14; col += 1) {
      cells.push({
        x: startX + col * 41,
        y,
        filled: (col * 3 + row * 5) % 11 < 3,
      })
    }
    lanes.push({ row, y, cells })
  }
  return lanes
})()

export function TraceIllustration() {
  return (
    <svg
      className="art-svg"
      viewBox="0 0 1440 340"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Halftone illustration of an instruction trace flowing into a reorder buffer and store queue."
    >
      <rect width="1440" height="340" fill="#141412" />
      <g fill="#f3f1ea" opacity="0.86">
        {TRACE_DOTS.map((dot, index) => (
          <circle key={index} cx={dot.x} cy={dot.y} r={dot.r} />
        ))}
      </g>

      <g stroke="#f3f1ea" strokeOpacity="0.08" strokeWidth="1">
        {[120, 240, 360, 480, 600, 720, 840, 960, 1080, 1200, 1320].map((x) => (
          <line key={x} x1={x} y1="0" x2={x} y2="340" />
        ))}
        {[85, 170, 255].map((y) => (
          <line key={y} x1="0" y1={y} x2="1440" y2={y} />
        ))}
      </g>

      <g stroke="#f3f1ea" strokeOpacity="0.55" strokeWidth="1" strokeDasharray="2 6">
        <line x1="0" y1="170" x2="500" y2="170" />
        <line x1="940" y1="170" x2="1440" y2="170" />
      </g>
      <g fill="#f3f1ea">
        {[84, 190, 296, 402].map((x) => (
          <circle key={x} cx={x} cy="170" r="3" />
        ))}
      </g>

      <g>
        <rect x="500" y="82" width="440" height="176" fill="#141412" fillOpacity="0.9" stroke="#f3f1ea" />
        <text x="523" y="104" className="art-label art-label--micro" fill="#f3f1ea">
          ROB / STORE QUEUE
        </text>
        <text x="917" y="104" textAnchor="end" className="art-label art-label--micro" fill="#f3f1ea" fillOpacity="0.7">
          3 × 10 STATE SLOTS
        </text>
        {ROB_CELLS.map((cell, index) => (
          <rect
            key={index}
            x={cell.x}
            y={cell.y}
            width="34"
            height="34"
            fill={cell.filled ? '#f3f1ea' : '#141412'}
            stroke="#f3f1ea"
            strokeOpacity={cell.filled ? 1 : 0.42}
          />
        ))}
        <text x="523" y="248" className="art-label art-label--micro" fill="#f3f1ea" fillOpacity="0.72">
          FETCH → ADMIT → RETIRE
        </text>
      </g>

      <line x1="500" y1="214" x2="500" y2="270" stroke="#f3f1ea" strokeOpacity="0.35" />
      <line x1="940" y1="214" x2="940" y2="270" stroke="#f3f1ea" strokeOpacity="0.35" />

      <g className="art-label" fill="#f3f1ea">
        <text x="40" y="46" fontSize="12" letterSpacing="0.08em">
          557.xz_r.qq100m.tr.bin
        </text>
        <text x="40" y="64" fontSize="11" fillOpacity="0.68">
          5,000 instructions · 10 features
        </text>
        <text x="1400" y="46" fontSize="12" textAnchor="end" letterSpacing="0.04em">
          Learned latency, advanced in parallel
        </text>
        <text x="40" y="312" fontSize="11" letterSpacing="0.18em" fillOpacity="0.7">
          FIG. 01 — TRACE CAPTURE
        </text>
        <text x="1400" y="312" fontSize="11" textAnchor="end" letterSpacing="0.18em" fillOpacity="0.7">
          SIMNET / ML ARCHITECTURE SIMULATOR
        </text>
      </g>
    </svg>
  )
}

export function ModelIllustration() {
  return (
    <svg
      className="art-svg"
      viewBox="0 0 1440 320"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Illustration of parallel out-of-order state-machine lanes over a halftone field."
    >
      <rect width="1440" height="320" fill="#e8e4da" />

      <g fill="#141412">
        {MODEL_DOTS.map((dot, index) => (
          <circle key={index} cx={dot.x} cy={dot.y} r={dot.r} opacity={dot.o} />
        ))}
      </g>

      <g fill="none" stroke="#141412" strokeOpacity="0.14">
        <circle cx="1100" cy="160" r="210" />
        <circle cx="1100" cy="160" r="150" />
        <circle cx="1100" cy="160" r="92" />
      </g>

      <g stroke="#141412" strokeOpacity="0.07">
        {[120, 240, 360, 480, 600, 720, 840, 960, 1080, 1200, 1320].map((x) => (
          <line key={x} x1={x} y1="0" x2={x} y2="320" />
        ))}
      </g>

      <g stroke="#141412" strokeOpacity="0.4" strokeWidth="1" strokeDasharray="2 6">
        {MODEL_LANES.map((lane) => (
          <line
            key={lane.row}
            x1={lane.cells[lane.cells.length - 1].x + 41}
            y1={lane.y + 12}
            x2="1320"
            y2={lane.y + 12}
          />
        ))}
      </g>

      {MODEL_LANES.map((lane) => (
        <g key={lane.row}>
          <text
            x="82"
            y={lane.y + 16}
            className="art-label"
            fontSize="10"
            letterSpacing="0.14em"
            fill="#141412"
            fillOpacity="0.66"
          >
            ROB {String(lane.row + 1).padStart(2, '0')}
          </text>
          <line x1="145" y1={lane.y + 12} x2={lane.cells[0].x - 8} y2={lane.y + 12} stroke="#141412" strokeOpacity="0.3" />
          {lane.cells.map((cell, index) => (
            <rect
              key={index}
              x={cell.x}
              y={cell.y}
              width="36"
              height="24"
              fill={cell.filled ? '#141412' : '#e8e4da'}
              stroke="#141412"
              strokeOpacity={cell.filled ? 1 : 0.38}
            />
          ))}
        </g>
      ))}

      <g className="art-label" fill="#141412">
        <text x="40" y="38" fontSize="11" letterSpacing="0.18em">
          FIG. 02 — PARALLEL ROB / SQ LANES
        </text>
        <text x="1400" y="38" fontSize="11" textAnchor="end" letterSpacing="0.14em" fillOpacity="0.7">
          ONE LEARNED TIMING MODEL, MANY STATE MACHINES
        </text>
        <text x="40" y="296" fontSize="12" fillOpacity="0.72">
          Each lane keeps its own context and clock state while latency prediction is batched.
        </text>
      </g>
    </svg>
  )
}
