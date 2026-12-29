export const MODEL_COLORS = {
  True: '#141412',
  CNN3: '#5d5a52',
  CNN7: '#3f5d57',
  CNN8: '#9a7b4f',
  E1DNet: '#8a5a44',
}

export const CHART = {
  grid: '#d4d2cc',
  axis: '#4b4b4b',
  tick: '#4b4b4b',
  tooltipBg: '#fcfcfd',
  tooltipBorder: '#d4d2cc',
  tooltipText: '#141412',
  bar: '#141412',
  mutedBar: '#5d5a52',
}

export const tooltipStyle = {
  background: CHART.tooltipBg,
  border: `1px solid ${CHART.tooltipBorder}`,
  borderRadius: 0,
  color: CHART.tooltipText,
  fontFamily: "'Host Grotesk', sans-serif",
  fontSize: 12,
  boxShadow: '0 3px 12px rgba(20, 20, 18, 0.08)',
}

export const tooltipLabelStyle = {
  color: CHART.tooltipText,
  fontFamily: "'Host Grotesk', sans-serif",
  fontSize: 11,
  fontWeight: 600,
}
