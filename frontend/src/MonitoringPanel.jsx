import { useEffect, useState } from 'react'
import { getApiError, getMonitoringMetrics, getMonitoringSummary } from './api.js'

const CROPS = ['potato', 'tomato', 'onion']
const HORIZONS = [1, 7]

function metric(value, suffix = '') {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return `${new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(Number(value))}${suffix}`
}

function PerformanceTable({ rows }) {
  return (
    <div className="monitoring-table-wrap">
      <table className="monitoring-table">
        <thead><tr>
          <th>Crop / horizon</th><th>Market / variety</th><th>Model</th><th>Evaluated</th>
          <th>MAE</th><th>RMSE</th><th>MAPE</th><th>Persistence MAE / RMSE / MAPE</th>
        </tr></thead>
        <tbody>{rows.map((row) => (
          <tr key={[row.commodity, row.market, row.variety, row.horizon_days, row.model_type, row.model_version].join('|')}>
            <td><strong>{row.commodity}</strong><span>{row.horizon_days}-day forecast</span></td>
            <td><strong>{row.market}</strong><span>{row.variety}</span></td>
            <td><strong className="monitoring-model">{row.model_type}</strong><span>{row.model_version}</span></td>
            <td>{row.evaluated_forecasts}</td><td>{metric(row.mae)}</td><td>{metric(row.rmse)}</td>
            <td>{metric(row.mape, '%')}</td>
            <td>{row.baseline_comparison
              ? `${metric(row.baseline_comparison.mae)} / ${metric(row.baseline_comparison.rmse)} / ${metric(row.baseline_comparison.mape, '%')}`
              : '—'}</td>
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}

export default function MonitoringPanel() {
  const [filters, setFilters] = useState({ commodity: '', horizon_days: '', start_date: '', end_date: '' })
  const [summary, setSummary] = useState(null)
  const [rows, setRows] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [retry, setRetry] = useState(0)
  const invalidRange = filters.start_date && filters.end_date && filters.start_date > filters.end_date

  useEffect(() => {
    if (invalidRange) {
      setError({ message: 'Start date must be on or before end date.' })
      setLoading(false)
      setSummary(null)
      setRows([])
      return undefined
    }
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    const params = Object.fromEntries(Object.entries(filters).filter(([, value]) => value !== ''))
    Promise.all([
      getMonitoringSummary(params, controller.signal),
      getMonitoringMetrics(params, controller.signal),
    ]).then(([summaryData, metricsData]) => {
      setSummary(summaryData)
      setRows(metricsData.metrics || [])
    }).catch((reason) => {
      const apiError = getApiError(reason)
      if (apiError) setError(apiError)
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false)
    })
    return () => controller.abort()
  }, [filters.commodity, filters.horizon_days, filters.start_date, filters.end_date, retry, invalidRange])

  const update = (name, value) => setFilters((current) => ({ ...current, [name]: value }))
  const retryLoad = () => setRetry((current) => current + 1)

  return (
    <section className="panel monitoring-panel" id="monitoring" aria-labelledby="monitoring-title">
      <div className="panel-heading">
        <div className="panel-icon monitoring-icon"><span aria-hidden="true">↗</span></div>
        <div><p className="eyebrow">LIVE MODEL MONITORING</p><h2 id="monitoring-title">Model performance</h2></div>
        <span className="monitoring-source">Measured against exact later observations</span>
      </div>

      <div className="monitoring-filters">
        <label>Crop<select aria-label="Filter monitoring by crop" value={filters.commodity} onChange={(event) => update('commodity', event.target.value)}>
          <option value="">All crops</option>{CROPS.map((crop) => <option key={crop} value={crop}>{crop}</option>)}
        </select></label>
        <label>Horizon<select aria-label="Filter monitoring by horizon" value={filters.horizon_days} onChange={(event) => update('horizon_days', event.target.value)}>
          <option value="">All horizons</option>{HORIZONS.map((days) => <option key={days} value={days}>{days} day{days === 1 ? '' : 's'}</option>)}
        </select></label>
        <label>Target from<input aria-label="Monitoring start date" type="date" value={filters.start_date} onChange={(event) => update('start_date', event.target.value)} /></label>
        <label>Target to<input aria-label="Monitoring end date" type="date" value={filters.end_date} onChange={(event) => update('end_date', event.target.value)} /></label>
      </div>

      {loading ? <div className="monitoring-state" role="status">Loading monitoring data…</div> : error ? (
        <div className="monitoring-state monitoring-error" role="alert"><strong>Couldn’t load monitoring data</strong><p>{error.message}</p><button type="button" onClick={retryLoad}>Try again</button></div>
      ) : !summary || summary.total_forecasts === 0 ? (
        <div className="monitoring-state"><strong>No forecasts recorded yet</strong><p>Successful prediction requests will appear here.</p></div>
      ) : (
        <>
          <div className="monitoring-summary-grid">
            <div><span>Total forecasts</span><strong>{summary.total_forecasts}</strong></div>
            <div><span>Evaluated</span><strong>{summary.evaluated_forecasts}</strong></div>
            <div><span>Pending exact observation</span><strong>{summary.pending_forecasts}</strong></div>
            <div><span>Not evaluable</span><strong>{summary.not_evaluable_forecasts}</strong></div>
          </div>
          {summary.evaluated_forecasts === 0 ? (
            <div className="monitoring-state monitoring-insufficient"><strong>Not enough evaluation data yet</strong><p>Forecasts are pending their exact target-date observations. This is not a model performance score.</p></div>
          ) : rows.length ? <PerformanceTable rows={rows} /> : (
            <div className="monitoring-state monitoring-insufficient"><strong>No evaluated forecasts match these filters</strong><p>Change the filters or wait for matching target-date observations.</p></div>
          )}
          {summary.evaluated_forecasts > 0 && <p className="monitoring-footnote">Metrics are grouped by exact crop, market, variety, horizon, model type, and version. Persistence comparison uses the same evaluated forecast events.</p>}
        </>
      )}
    </section>
  )
}
