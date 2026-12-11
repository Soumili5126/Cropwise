import { useEffect, useMemo, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { getApiError, getPriceHistory } from './api.js'

const RANGE_OPTIONS = [
  { key: '7d', label: 'Last 7 days', days: 7 },
  { key: '30d', label: 'Last 30 days', days: 30 },
  { key: '90d', label: 'Last 90 days', days: 90 },
  { key: '1y', label: 'Last 1 year' },
]

function isoDate(date) {
  const year = date.getFullYear()
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${year}-${month}-${day}`
}

function localToday() {
  return isoDate(new Date())
}

export function getDateRange(mode, customStart, customEnd, today = new Date()) {
  if (mode === 'custom') {
    return customStart && customEnd ? { start_date: customStart, end_date: customEnd } : null
  }
  const range = RANGE_OPTIONS.find((option) => option.key === mode)
  if (!range) return null
  const end = new Date(today.getFullYear(), today.getMonth(), today.getDate())
  const start = new Date(end)
  if (range.days) start.setDate(start.getDate() - range.days + 1)
  else start.setFullYear(start.getFullYear() - 1)
  return { start_date: isoDate(start), end_date: isoDate(end) }
}

function formatPrice(value) {
  return new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(Number(value))
}

function formatAxisDate(value) {
  const date = new Date(`${value}T00:00:00`)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })
}

function PriceTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return (
    <div className="chart-tooltip">
      <strong>{formatAxisDate(label)}</strong>
      {payload.map((entry) => (
        <div className="tooltip-row" key={entry.dataKey}>
          <span className="tooltip-swatch" style={{ background: entry.color }} />
          <span>{entry.name}</span>
          <b>₹{formatPrice(entry.value)}</b>
        </div>
      ))}
      <small>INR per quintal</small>
    </div>
  )
}

function ChartLegend() {
  return (
    <div className="chart-legend" aria-label="Historical series legend">
      <span><i className="legend-modal" />Modal price</span>
      <span><i className="legend-min" />Minimum</span>
      <span><i className="legend-max" />Maximum</span>
      <span className="legend-actual-note">Actual observations</span>
    </div>
  )
}

export default function PriceHistory({ commodity, market, variety, compact = false, showTable = false }) {
  const [rangeMode, setRangeMode] = useState('1y')
  const [customStart, setCustomStart] = useState('')
  const [customEnd, setCustomEnd] = useState(localToday())
  const [records, setRecords] = useState([])
  const [history, setHistory] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [retryKey, setRetryKey] = useState(0)
  const dateRange = useMemo(
    () => getDateRange(rangeMode, customStart, customEnd),
    [rangeMode, customStart, customEnd],
  )
  const customRangeError = rangeMode === 'custom' && customStart && customEnd && customStart > customEnd
    ? 'Start date must be on or before end date.'
    : null

  useEffect(() => {
    if (!commodity || !market || !variety || !dateRange || customRangeError) {
      setRecords([])
      setHistory(null)
      setError(null)
      setLoading(false)
      return undefined
    }
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    getPriceHistory({ commodity, market, variety, ...dateRange }, controller.signal)
      .then((data) => {
        setHistory(data)
        setRecords(data.records || [])
      })
      .catch((reason) => {
        const apiError = getApiError(reason)
        if (apiError) setError(apiError)
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [commodity, market, variety, dateRange, retryKey, customRangeError])

  const hasSeries = Boolean(commodity && market && variety)
  const rangeLabel = rangeMode === 'custom'
    ? (customStart && customEnd ? `${customStart} — ${customEnd}` : 'Choose a start and end date')
    : RANGE_OPTIONS.find((option) => option.key === rangeMode)?.label

  return (
    <div className={`price-history-content ${compact ? 'price-history-compact' : ''}`}>
      <div className="history-controls">
        <div className="range-tabs" role="group" aria-label="Price history date range">
          {RANGE_OPTIONS.map((option) => (
            <button key={option.key} type="button" className={rangeMode === option.key ? 'range-tab active' : 'range-tab'} aria-pressed={rangeMode === option.key} onClick={() => setRangeMode(option.key)}>{option.label}</button>
          ))}
          <button type="button" className={rangeMode === 'custom' ? 'range-tab active' : 'range-tab'} aria-pressed={rangeMode === 'custom'} onClick={() => setRangeMode('custom')}>Custom</button>
        </div>
        {rangeMode === 'custom' && (
          <div className="custom-range-fields">
            <label>From<input aria-label="Start date" type="date" max={localToday()} value={customStart} onChange={(event) => setCustomStart(event.target.value)} /></label>
            <label>To<input aria-label="End date" type="date" max={localToday()} value={customEnd} onChange={(event) => setCustomEnd(event.target.value)} /></label>
          </div>
        )}
      </div>

      <div className="chart-meta-row">
        <span>{rangeLabel}</span>
        <span className="chart-unit">₹ INR / quintal</span>
      </div>

      {!hasSeries ? (
        <div className="chart-state"><span className="chart-state-mark">—</span><strong>Select a crop, market and variety</strong><p>Historical observations will appear here for the selected series.</p></div>
      ) : customRangeError ? (
        <div className="chart-state chart-state-error" role="alert"><strong>{customRangeError}</strong></div>
      ) : rangeMode === 'custom' && !dateRange ? (
        <div className="chart-state"><span className="chart-state-mark">↔</span><strong>Choose a date range</strong><p>Select both dates to load matching observations.</p></div>
      ) : loading ? (
        <div className="chart-loading" role="status" aria-label="Loading price history"><span className="chart-spinner" /><span>Loading observed prices…</span><div className="chart-skeleton" /></div>
      ) : error ? (
        <div className="chart-state chart-state-error" role="alert"><span className="chart-state-mark">!</span><strong>Couldn’t load price history</strong><p>{error.message}</p><button type="button" className="history-retry" onClick={() => setRetryKey((value) => value + 1)}>Try again</button></div>
      ) : records.length === 0 ? (
        <div className="chart-state"><span className="chart-state-mark">∅</span><strong>No observations in this period</strong><p>No cleaned mandi records were returned for {commodity}, {market}, {variety} between the selected dates.</p></div>
      ) : (
        <>
          <div className="chart-legend-row"><ChartLegend /><span>{history?.total_records} actual observation{history?.total_records === 1 ? '' : 's'}</span></div>
          <div className="price-chart-wrap" role="img" aria-label={`Actual historical minimum, modal and maximum prices for ${variety} at ${market}`}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={records} margin={{ top: 7, right: 12, left: 2, bottom: 1 }}>
                <CartesianGrid stroke="#edf0eb" strokeDasharray="3 5" vertical={false} />
                <XAxis dataKey="date" tickFormatter={formatAxisDate} tickLine={false} axisLine={false} minTickGap={24} tick={{ fill: '#87938a', fontSize: 10 }} />
                <YAxis tickFormatter={(value) => formatPrice(value)} tickLine={false} axisLine={false} width={58} tick={{ fill: '#87938a', fontSize: 10 }} domain={['auto', 'auto']} />
                <Tooltip content={<PriceTooltip />} />
                <Line name="Modal price" dataKey="modal_price" type="linear" stroke="#39744a" strokeWidth={2.5} dot={{ r: 2.5, fill: '#39744a', strokeWidth: 0 }} activeDot={{ r: 5 }} connectNulls={false} isAnimationActive={false} />
                <Line name="Minimum" dataKey="min_price" type="linear" stroke="#8cac66" strokeWidth={1.6} dot={false} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
                <Line name="Maximum" dataKey="max_price" type="linear" stroke="#c8a24b" strokeWidth={1.6} dot={false} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="chart-footnote">Each plotted point is an actual observation returned by the cleaned-data API. Missing dates are not filled.</p>
          {showTable && <div className="observations-table-wrap">
            <div className="observations-table-heading"><h3>Historical observations</h3><span>{records.length} actual records in this range</span></div>
            <table className="observations-table">
              <thead><tr><th scope="col">Date</th><th scope="col">Minimum</th><th scope="col">Modal</th><th scope="col">Maximum</th><th scope="col">Type</th></tr></thead>
              <tbody>{[...records].reverse().map((record) => <tr key={`${record.date}|${record.market}|${record.variety}`}><td>{formatAxisDate(record.date)}</td><td>₹{formatPrice(record.min_price)}</td><td className="observation-modal">₹{formatPrice(record.modal_price)}</td><td>₹{formatPrice(record.max_price)}</td><td><span className="actual-badge">Actual</span></td></tr>)}</tbody>
            </table>
          </div>}
        </>
      )}
    </div>
  )
}
