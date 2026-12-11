import { useEffect, useState } from 'react'
import { getApiError, getDataMonitoringSummary, getMarketFreshness, getModelReadiness } from './api.js'

function dateLabel(value) {
  if (!value) return 'No observation'
  const parsed = new Date(`${value}T00:00:00`)
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })
}

export default function DataMonitoringPanel() {
  const [summary, setSummary] = useState(null)
  const [rows, setRows] = useState([])
  const [readiness, setReadiness] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    Promise.all([
      getDataMonitoringSummary(controller.signal),
      getMarketFreshness({}, controller.signal),
      getModelReadiness(controller.signal),
    ]).then(([summaryData, freshnessData, readinessData]) => {
      setSummary(summaryData)
      setRows(freshnessData.series || [])
      setReadiness(readinessData)
    }).catch((reason) => {
      const apiError = getApiError(reason)
      if (apiError) setError(apiError)
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false)
    })
    return () => controller.abort()
  }, [retry])

  const latestRefresh = summary?.latest_refresh || {}
  const featureGeneration = latestRefresh.feature_generation || {}
  const trainingPreparation = latestRefresh.training_dataset_preparation || {}

  return (
    <section className="panel monitoring-panel data-monitoring-panel" id="data-monitoring" aria-labelledby="data-monitoring-title">
      <div className="panel-heading">
        <div className="panel-icon history-icon"><span aria-hidden="true">↻</span></div>
        <div><p className="eyebrow">DATA PIPELINE</p><h2 id="data-monitoring-title">Refresh &amp; data freshness</h2></div>
        {summary && <span className="monitoring-source">As of {dateLabel(summary.as_of_date)}</span>}
      </div>
      {loading ? <div className="monitoring-state" role="status">Loading data refresh status…</div> : error ? (
        <div className="monitoring-state monitoring-error" role="alert"><strong>Couldn’t load data monitoring</strong><p>{error.message}</p><button type="button" onClick={() => setRetry((value) => value + 1)}>Try again</button></div>
      ) : !summary ? (
        <div className="monitoring-state"><strong>No monitoring summary available</strong></div>
      ) : (
        <>
          <div className="monitoring-summary-grid">
            <div><span>Latest refresh</span><strong className="data-status-value">{summary.latest_refresh?.status || 'No history'}</strong></div>
            <div><span>API collection</span><strong className="data-status-value">{latestRefresh.api_collection_status || 'Not reported'}</strong></div>
            <div><span>Feature generation</span><strong className="data-status-value">{featureGeneration.status || 'Not reported'}</strong><small>{featureGeneration.crops_generated ?? 0} crops generated</small></div>
            <div><span>Training preparation</span><strong className="data-status-value">{trainingPreparation.status || 'Not reported'}</strong><small>{trainingPreparation.csvs_regenerated ?? 0} CSVs · {trainingPreparation.target_rows_added ?? 0} new targets · {trainingPreparation.validation_failures ?? 0} validation failures</small></div>
            <div><span>Last successful refresh</span><strong className="data-status-value">{summary.last_successful_refresh ? dateLabel(summary.last_successful_refresh.ended_at?.slice(0, 10) || summary.last_successful_refresh.started_at?.slice(0, 10)) : 'None'}</strong></div>
            <div><span>Fetched / added</span><strong>{summary.latest_refresh ? `${summary.latest_refresh.records_fetched ?? 0} / ${summary.latest_refresh.records_added ?? 0}` : '—'}</strong></div>
            <div><span>Failed attempts</span><strong>{summary.refresh_counts.failure}</strong></div>
            <div><span>Freshness limit</span><strong>{summary.freshness_threshold_days} days</strong></div>
          </div>
          <div className="data-monitoring-crops">
            {Object.entries(summary.crops || {}).map(([crop, coverage]) => (
              <div key={crop}><strong>{crop}</strong><span>Latest: {dateLabel(coverage.latest_observation_date)}</span><small>{coverage.fresh_series} fresh · {coverage.stale_series} stale · {coverage.missing_series} missing</small></div>
            ))}
          </div>
          {rows.length ? (
            <div className="monitoring-table-wrap">
              <table className="monitoring-table data-monitoring-table">
                <thead><tr><th>Crop</th><th>Market / variety</th><th>Observations</th><th>Latest date</th><th>Age</th><th>Last 30 days</th><th>Freshness / history</th></tr></thead>
                <tbody>{rows.map((row) => (
                  <tr key={`${row.Commodity}|${row.Market}|${row.Variety}`}>
                    <td><strong>{row.Crop}</strong></td>
                    <td><strong>{row.Market}</strong><span>{row.Variety}</span></td>
                    <td>{row.Total_Observations}</td><td>{dateLabel(row.Latest_Observation_Date)}</td>
                    <td>{row.Days_Since_Latest ?? '—'}</td><td>{row.Observations_Last_30_Days}</td>
                    <td><span className={`data-status data-status-${row.Freshness_Status || 'unknown'}`}>{(row.Freshness_Status || 'unknown').replaceAll('_', ' ')}</span><span className={`data-status data-status-${row.History_Status || 'unknown'}`}>{(row.History_Status || 'unknown').replaceAll('_', ' ')}</span></td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          ) : <div className="monitoring-state"><strong>No market series are currently available.</strong></div>}
          <div className="readiness-section">
            <div className="readiness-heading">
              <div><p className="eyebrow">EXPERIMENT TRACKING</p><h3>Model readiness by exact series</h3></div>
              {readiness && <span className="monitoring-source">As of {dateLabel(readiness.as_of_date)}</span>}
            </div>
            {!readiness ? <div className="monitoring-state">Model readiness is unavailable.</div> : <>
              <div className="monitoring-summary-grid readiness-summary-grid">
                <div><span>Fresh series</span><strong>{readiness.summary.fresh_series}</strong></div>
                <div><span>Stale series</span><strong>{readiness.summary.stale_series}</strong></div>
                <div><span>Eligible experiments</span><strong>{readiness.summary.eligible_for_experimental_evaluation}</strong></div>
                <div><span>In production registry</span><strong>{readiness.summary.already_in_production_registry}</strong></div>
                <div><span>Not yet eligible</span><strong>{readiness.summary.not_yet_eligible}</strong></div>
              </div>
              {readiness.series?.length ? <div className="monitoring-table-wrap">
                <table className="monitoring-table readiness-table">
                  <thead><tr><th>Crop</th><th>Exact market / variety</th><th>Horizon</th><th>Freshness</th><th>Train</th><th>Validation</th><th>Test</th><th>Readiness</th></tr></thead>
                  <tbody>{readiness.series.map((item) => (
                    <tr key={`${item.Commodity}|${item.Market}|${item.Variety}|${item.Horizon_Days}`}>
                      <td><strong>{item.Crop}</strong></td>
                      <td><strong>{item.Market}</strong><span>{item.Variety}</span></td>
                      <td>{item.Horizon_Days}-day</td>
                      <td><span className={`data-status data-status-${item.Freshness_Status}`}>{item.Freshness_Status}</span></td>
                      <td>{item.Train_Rows}</td><td>{item.Validation_Rows}</td><td>{item.Test_Rows}</td>
                      <td className="readiness-status-cell">{item.Readiness_Status}</td>
                    </tr>
                  ))}</tbody>
                </table>
              </div> : <div className="monitoring-state"><strong>No series readiness data is available.</strong></div>}
              <p className="monitoring-footnote">Each exact crop, market, variety, and horizon is split chronologically with the horizon embargo. Experimental eligibility does not indicate model quality or production approval.</p>
            </>}
          </div>
          {summary.warnings?.length > 0 && <div className="data-monitoring-warning" role="status">{summary.warnings.join(' ')}</div>}
          <p className="monitoring-footnote">Market labels remain separate. “Insufficient history” means fewer than {summary.insufficient_history_observations} observations; freshness is assessed independently.</p>
        </>
      )}
    </section>
  )
}
