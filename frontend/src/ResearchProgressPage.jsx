import { useCallback, useEffect, useRef, useState } from 'react'
import { getApiError, getResearchProgress, getResearchReadiness } from './api.js'
import DistrictObservationExplorer from './DistrictObservationExplorer.jsx'

const number = (value) => value === null || value === undefined ? '—' : new Intl.NumberFormat('en-IN').format(value)

function dateLabel(value, includeTime = false) {
  if (!value) return 'Unavailable'
  const parsed = new Date(value)
  if (Number.isNaN(parsed.getTime())) return 'Unavailable'
  return new Intl.DateTimeFormat('en-IN', {
    day: 'numeric', month: 'short', year: 'numeric',
    ...(includeTime ? { hour: '2-digit', minute: '2-digit', timeZoneName: 'short' } : {}),
  }).format(parsed)
}

function Eligibility({ label, value }) {
  if (!value) return <div className="research-eligibility unavailable"><span>{label}</span><strong>Unavailable</strong></div>
  return <div className="research-eligibility"><span>{label}</span><strong>{number(value.eligible_count)} <small>/ {number(value.reviewed_count)} series</small></strong></div>
}

function PilotCard({ pilot }) {
  const unavailable = !pilot.available
  return <article className={`research-pilot-card ${unavailable ? 'is-unavailable' : ''}`}>
    <div className="research-card-topline"><span className="research-crop-label">{pilot.crop} · West Bengal</span><span className={`research-status-pill ${unavailable ? 'status-unavailable' : 'status-complete'}`}>{unavailable ? 'Summary unavailable' : pilot.status}</span></div>
    <h2>{pilot.district}</h2>
    <div className="research-facts">
      <div><span>Unique observations</span><strong>{number(pilot.unique_observation_count)}</strong></div>
      <div><span>Exact markets</span><strong>{number(pilot.exact_market_count)}</strong></div>
      <div><span>Exact varieties</span><strong>{number(pilot.exact_variety_count)}</strong></div>
    </div>
    <div className="research-dates">
      <p><span>Source retrieved</span><strong>{dateLabel(pilot.source_retrieval_date)}</strong></p>
      <p><span>Latest observation</span><strong>{dateLabel(pilot.latest_observation_date)}</strong></p>
    </div>
    {unavailable ? <div className="research-warning" role="status">{pilot.quality_warnings?.[0] || 'Approved summary is unavailable.'}</div> : <>
      <div className={`research-freshness ${pilot.freshness_status === 'stale' ? 'freshness-stale' : 'freshness-current'}`} role={pilot.freshness_status === 'stale' ? 'alert' : 'status'}>
        <span className="freshness-indicator" />
        {pilot.freshness_status === 'fresh' ? `Latest district observation is ${number(pilot.days_since_latest_observation)} days old` : `Latest district observation is stale · ${number(pilot.days_since_latest_observation)} days old`}
      </div>
      <div className="research-eligibility-grid">
        <Eligibility label="Historical visualization" value={pilot.historical_visualization} />
        <Eligibility label="1-day research screen" value={pilot.one_day_research} />
        <Eligibility label="7-day research screen" value={pilot.seven_day_research} />
      </div>
      {pilot.quality_warnings?.length > 0 && <ul className="research-warning-list">{pilot.quality_warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>}
    </>}
    <p className="research-updated">Summary updated {dateLabel(pilot.last_updated_at, true)}</p>
  </article>
}

function MilestoneTimeline({ milestones }) {
  return <section className="research-section panel" aria-labelledby="research-timeline-title">
    <div className="research-section-heading"><div><p className="eyebrow">RESEARCH MILESTONES</p><h2 id="research-timeline-title">Pilot progress</h2></div></div>
    {!milestones?.length ? <p className="research-empty">Milestone information is unavailable.</p> : <ol className="research-timeline">
      {milestones.map((item) => <li key={item.id} className={`milestone-${item.status}`}>
        <span className="timeline-marker" aria-hidden="true">{item.status === 'complete' ? '✓' : item.status === 'not_started' ? '·' : '?'}</span>
        <div><strong>{item.label}</strong><span>{item.status === 'complete' ? dateLabel(item.date) : item.status === 'not_started' ? 'Not started' : 'Status unavailable'}</span></div>
      </li>)}
    </ol>}
  </section>
}

function BenchmarkPanel({ benchmark }) {
  if (!benchmark) return <section className="research-section panel" aria-labelledby="research-benchmark-title">
    <div className="research-section-heading"><div><p className="eyebrow">COMPARATIVE EXPERIMENT</p><h2 id="research-benchmark-title">Nadia–Hooghly benchmark</h2></div></div>
    <p className="research-empty">Benchmark summary is unavailable. No performance claims are shown.</p>
  </section>

  return <section className="research-section panel" aria-labelledby="research-benchmark-title">
    <div className="research-section-heading"><div><p className="eyebrow">COMPARATIVE EXPERIMENT</p><h2 id="research-benchmark-title">Nadia–Hooghly benchmark</h2></div><span className="benchmark-status">Completed · {dateLabel(benchmark.analysis_date)}</span></div>
    <div className="benchmark-summary-grid">
      <div><span>Evaluation windows</span><strong>{number(benchmark.window_count)}</strong></div>
      <div><span>Eligible series-windows</span><strong>{number(benchmark.evaluated_series_windows)}</strong></div>
      <div><span>Production integration</span><strong>No</strong></div>
    </div>
    <h3 className="benchmark-subtitle">Persistence MAE wins</h3>
    <div className="benchmark-win-grid">{benchmark.persistence_mae_win_rates.map((item) => <div key={`${item.district}-${item.horizon_days}`}>
      <span>{item.district} · {item.horizon_days}-day</span>
      <strong>{number(item.wins)} / {number(item.series_windows)} windows</strong>
      <small>{Math.round(item.win_rate * 100)}% of evaluated series-windows</small>
    </div>)}</div>
    <p className="research-caveat">These results describe a small historical research benchmark. Research eligibility and baseline results do not indicate production model availability or forecast skill on future data.</p>
    {benchmark.limitations?.length > 0 && <ul className="research-warning-list">{benchmark.limitations.map((limitation) => <li key={limitation}>{limitation}</li>)}</ul>}
  </section>
}

function ReadinessPanel({ assessment, error }) {
  return <section className="research-section panel readiness-panel" aria-labelledby="research-readiness-title">
    <div className="research-section-heading"><div><p className="eyebrow">EVIDENCE ASSESSMENT</p><h2 id="research-readiness-title">Research readiness</h2></div>
      {assessment?.assessed_at && <span className="benchmark-status">Assessed {dateLabel(assessment.assessed_at, true)}</span>}</div>
    <p className="research-caveat">Dimensions are assessed independently. Eligibility and completed experiments do not mean production readiness.</p>
    {error ? <p className="research-empty" role="alert">Readiness assessment is unavailable: {error.message}</p> : !assessment ? <p className="research-empty" role="status">Loading evidence assessment…</p> : <>
      <div className="readiness-districts">{assessment.districts.map((district) => <article className="readiness-district" key={district.district}>
        <div className="research-section-heading"><h3>{district.district} · {district.crop}</h3><span className="research-status-pill status-complete">{district.assessment_status.replaceAll('_', ' ')}</span></div>
        <div className="readiness-dimension-grid">{Object.entries(district.dimensions).map(([key, dimension]) => <div className="readiness-dimension" key={key}>
          <span>{key.replaceAll('_', ' ')}</span><strong>{dimension.status.replaceAll('_', ' ')}</strong>
          {dimension.limitations?.length > 0 && <small>{dimension.limitations[0]}</small>}
        </div>)}</div>
        <details><summary>Exact market/variety assessments ({number(district.series.length)})</summary>
          {district.series.length ? <div className="readiness-series-list">{district.series.map((series) => <article key={`${series.market}\u0000${series.variety}`}>
            <h4>{series.market} / {series.variety}</h4>
            <p>Freshness: <strong>{series.data_freshness}</strong> · Data quality: <strong>{series.data_quality.replaceAll('_', ' ')}</strong></p>
            <p>1-day: {series.forecasting_research_eligibility['1']} · 7-day: {series.forecasting_research_eligibility['7']} · Experiment: {series.out_of_sample_evaluation.status.replaceAll('_', ' ')} · Stability: {series.performance_stability.status.replaceAll('_', ' ')}</p>
            {series.evaluation_metrics.map((metric, index) => <p key={index}>Horizon {metric.horizon_days ?? 'experiment'}: {Object.entries(metric).filter(([key]) => key !== 'horizon_days' && key !== 'status').map(([method, values]) => `${method} ${values.MAE !== undefined ? `MAE ${values.MAE.toFixed(2)}` : ''}`).join(' · ') || 'Metrics unavailable in summary artifact'}</p>)}
            {!series.evaluation_metrics.length && series.out_of_sample_evaluation.status === 'experiment_completed' && <p>Experiment recorded; per-series metrics are unavailable in the connected summary artifact.</p>}
            {series.limitations.map((limitation) => <small key={limitation}>{limitation}</small>)}
          </article>)}</div> : <p className="research-empty">No exact series records are available from approved artifacts.</p>}
        </details>
        <p className="readiness-evidence">Evidence: {district.evidence_references.join(' · ')}</p>
      </article>)}</div>
      <details className="readiness-criteria"><summary>Classification criteria</summary><ul>{assessment.classification_criteria.map((criterion) => <li key={criterion}>{criterion}</li>)}</ul></details>
    </>}
  </section>
}

export default function ResearchProgressPage() {
  const [data, setData] = useState(null)
  const [readiness, setReadiness] = useState(null)
  const [readinessError, setReadinessError] = useState(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)
  const [error, setError] = useState(null)
  const [retry, setRetry] = useState(0)
  const refreshInterval = useRef(300000)

  const refresh = useCallback(async (signal, { silent = false } = {}) => {
    if (!silent) { setLoading(true); setRefreshing(true) }
    setError(null)
    try {
      const [progressResult, readinessResult] = await Promise.allSettled([getResearchProgress(signal), getResearchReadiness(signal)])
      if (!signal?.aborted) {
        if (progressResult.status === 'fulfilled') {
          setData(progressResult.value)
          refreshInterval.current = (progressResult.value.refresh_interval_seconds || 300) * 1000
        } else throw progressResult.reason
        if (readinessResult.status === 'fulfilled') { setReadiness(readinessResult.value); setReadinessError(null) }
        else setReadinessError(getApiError(readinessResult.reason))
      }
    } catch (requestError) {
      if (requestError.code !== 'ERR_CANCELED' && !signal?.aborted) setError(getApiError(requestError))
    } finally {
      if (!signal?.aborted) { setLoading(false); setRefreshing(false) }
    }
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    refresh(controller.signal)
    const interval = window.setInterval(() => refresh(controller.signal, { silent: true }), refreshInterval.current)
    return () => { controller.abort(); window.clearInterval(interval) }
  }, [refresh, retry])

  return <div className="research-page">
    <section className="research-hero">
      <div><p className="eyebrow">WEST BENGAL · RESEARCH ONLY</p><h1>Research progress</h1><p>Track district data qualification and controlled market research. These pilots are separate from production forecasts.</p></div>
      <button className="research-refresh-button" type="button" onClick={() => setRetry((value) => value + 1)} disabled={refreshing}>
        <span aria-hidden="true">↻</span> {refreshing ? 'Refreshing…' : 'Refresh summaries'}
      </button>
      {data?.refreshed_at && <span className="research-refresh-time">Updated {dateLabel(data.refreshed_at, true)} · refreshes every {Math.round((data.refresh_interval_seconds || 300) / 60)} min</span>}
    </section>

    {loading && !data ? <div className="research-load-state" role="status">Loading approved research summaries…</div> : error && !data ? <div className="research-load-state research-load-error" role="alert"><strong>Research summaries could not be loaded</strong><span>{error.message}</span><button type="button" onClick={() => setRetry((value) => value + 1)}>Try again</button></div> : !data ? <div className="research-load-state">No research summary is available.</div> : <>
      {error && <div className="research-refresh-error" role="alert">The latest refresh failed: {error.message}. Showing the last successful summary.</div>}
      <section className="research-pilot-grid" aria-label="District pilot summaries">
        {data.pilots.length ? data.pilots.map((pilot) => <PilotCard key={pilot.district} pilot={pilot} />)
          : <div className="research-load-state">No approved research pilot summaries are available.</div>}
      </section>
      <div className="research-lower-grid">
        <MilestoneTimeline milestones={data.milestones} />
        <BenchmarkPanel benchmark={data.benchmark} />
      </div>
      <ReadinessPanel assessment={readiness} error={readinessError} />
      <DistrictObservationExplorer />
      <p className="research-production-note">Research eligibility is an evidence screen only. No district pilot in this dashboard is added to production model selection or the prediction API.</p>
    </>}
  </div>
}
