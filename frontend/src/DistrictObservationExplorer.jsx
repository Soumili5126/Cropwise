import { useEffect, useMemo, useState } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { getResearchApiError, getResearchObservations } from './api.js'

const PAGE_SIZE = 50
const number = (value) => value === null || value === undefined ? 'Unavailable' : new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(value)
const dateLabel = (value) => {
  if (!value) return 'Unavailable'
  const parsed = new Date(`${value}T00:00:00`)
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })
}

function ObservationTooltip({ active, payload, label }) {
  if (!active || !payload?.length) return null
  return <div className="explorer-tooltip"><strong>{dateLabel(label)}</strong><span>Modal price · ₹{number(payload[0].value)} / quintal</span></div>
}

export default function DistrictObservationExplorer() {
  const [districts, setDistricts] = useState([])
  const [district, setDistrict] = useState('')
  const [commodity, setCommodity] = useState('')
  const [market, setMarket] = useState('')
  const [variety, setVariety] = useState('')
  const [startDate, setStartDate] = useState('')
  const [endDate, setEndDate] = useState('')
  const [page, setPage] = useState(1)
  const [payload, setPayload] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [retry, setRetry] = useState(0)

  const request = useMemo(() => {
    if (!district) return {}
    return {
      district,
      ...(commodity ? { commodity } : {}),
      ...(market ? { market } : {}),
      ...(variety ? { variety } : {}),
      ...(startDate ? { start_date: startDate } : {}),
      ...(endDate ? { end_date: endDate } : {}),
      page,
      page_size: PAGE_SIZE,
    }
  }, [district, commodity, market, variety, startDate, endDate, page])

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setError(null)
    getResearchObservations(request, controller.signal)
      .then((data) => {
        if (controller.signal.aborted) return
        setDistricts(data.districts || [])
        setPayload(data)
        if (!district) {
          const firstAvailable = (data.districts || []).find((item) => item.available)
          if (firstAvailable) setDistrict(firstAvailable.district)
        }
      })
      .catch((reason) => {
        const apiError = getResearchApiError(reason)
        if (apiError && !controller.signal.aborted) setError(apiError)
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [request, district, retry])

  const options = payload?.options || { commodities: [], markets: [], varieties: [] }
  const summary = payload?.summary
  const pagination = payload?.pagination
  const pageCount = Math.max(pagination?.total_pages || 0, 1)

  function changeDistrict(value) {
    setDistrict(value)
    setCommodity('')
    setMarket('')
    setVariety('')
    setStartDate('')
    setEndDate('')
    setPage(1)
  }

  return <section className="district-explorer panel" aria-labelledby="district-explorer-title">
    <div className="research-section-heading explorer-heading">
      <div><p className="eyebrow">OBSERVATION LEVEL · RESEARCH ONLY</p><h2 id="district-explorer-title">District observation explorer</h2><p>Inspect source observations from the isolated district research datasets. These are not production forecasts.</p></div>
      <span className="explorer-record-unit">Prices: INR / quintal</span>
    </div>

    <div className="explorer-filters">
      <label>Research district<select aria-label="Research district" value={district} onChange={(event) => changeDistrict(event.target.value)}>
        <option value="">Select a district</option>{districts.map((item) => <option key={item.district} value={item.district} disabled={!item.available}>{item.district} · {item.crop}{item.available ? '' : ' · dataset unavailable'}</option>)}
      </select></label>
      <label>Commodity<select aria-label="Explorer commodity" value={commodity} disabled={!district || loading} onChange={(event) => { setCommodity(event.target.value); setMarket(''); setVariety(''); setPage(1) }}>
        <option value="">All commodities</option>{options.commodities.map((item) => <option key={item} value={item}>{item}</option>)}
      </select></label>
      <label>Exact market<select aria-label="Explorer market" value={market} disabled={!district || loading} onChange={(event) => { setMarket(event.target.value); setVariety(''); setPage(1) }}>
        <option value="">All exact market labels</option>{options.markets.map((item) => <option key={item} value={item}>{item}</option>)}
      </select></label>
      <label>Exact variety<select aria-label="Explorer variety" value={variety} disabled={!district || loading} onChange={(event) => { setVariety(event.target.value); setPage(1) }}>
        <option value="">All exact varieties</option>{options.varieties.map((item) => <option key={item} value={item}>{item}</option>)}
      </select></label>
      <label>Start date<input aria-label="Explorer start date" type="date" value={startDate} max={endDate || undefined} disabled={!district || loading} onChange={(event) => { setStartDate(event.target.value); setPage(1) }} /></label>
      <label>End date<input aria-label="Explorer end date" type="date" value={endDate} min={startDate || undefined} disabled={!district || loading} onChange={(event) => { setEndDate(event.target.value); setPage(1) }} /></label>
    </div>

    {error ? <div className="explorer-state explorer-error" role="alert"><strong>District observations could not be loaded</strong><span>{error.message}</span><button type="button" onClick={() => setRetry((value) => value + 1)}>Try again</button></div>
      : loading && !payload?.district ? <div className="explorer-state" role="status">Loading district research data…</div>
        : !districts.some((item) => item.available) ? <div className="explorer-state">Approved district datasets are unavailable.</div>
          : district && summary ? <>
            <p className="explorer-source-note">Dataset: <strong>{payload.source_metadata.source}</strong> · Retrieved {dateLabel(payload.source_metadata.retrieved_at?.slice(0, 10))}. Table rows are exact-deduplicated source records; retained conflict variants are flagged. Exact duplicate source rows are not shown in the table.</p>
            <div className="explorer-stat-grid" aria-label="Observation summary statistics">
              <div><span>Total source records</span><strong>{number(summary.total_source_records)}</strong><small>Original records in matched source pages, including duplicates</small></div>
              <div><span>Exact-deduplicated records</span><strong>{number(summary.unique_observations_after_exact_deduplication)}</strong><small>Curated table population, including conflict variants</small></div>
              <div><span>Conflicting observation keys</span><strong>{number(summary.conflicting_observation_count)}</strong><small>Every retained variant is marked in the table</small></div>
              <div><span>Markets · varieties</span><strong>{number(summary.market_count)} · {number(summary.variety_count)}</strong><small>Exact labels in the selected population</small></div>
              <div><span>Date coverage</span><strong>{dateLabel(summary.earliest_observation_date)} – {dateLabel(summary.latest_observation_date)}</strong><small>Selected exact-deduplicated records</small></div>
              <div><span>Average modal price</span><strong>{summary.average_modal_price === null ? 'Unavailable' : `₹${number(summary.average_modal_price)}`}</strong><small>{number(summary.average_modal_price_observation_count)} qualified, conflict-free observations · INR/quintal</small></div>
            </div>
            <p className="explorer-method-note">Average uses valid prices from conflict-free observations whose exact market/variety series passed the historical-visualization screen. It is descriptive, not a forecast.</p>

            <div className="explorer-chart-panel">
              <div className="explorer-subheading"><div><h3>Historical modal price</h3><p>Actual observations only · missing dates are not filled</p></div><span>₹ / quintal</span></div>
              {payload.chart.available ? <div className="explorer-chart" role="img" aria-label={`Historical modal prices for ${market} / ${variety}`}>
                <ResponsiveContainer width="100%" height="100%"><LineChart data={payload.chart.records} margin={{ top: 10, right: 18, left: 8, bottom: 4 }}>
                  <CartesianGrid stroke="#e8eee7" strokeDasharray="3 5" vertical={false} />
                  <XAxis dataKey="date" tickFormatter={dateLabel} minTickGap={30} tickLine={false} axisLine={false} />
                  <YAxis tickFormatter={(value) => number(value)} width={64} tickLine={false} axisLine={false} domain={['auto', 'auto']} />
                  <Tooltip content={<ObservationTooltip />} />
                  <Line dataKey="modal_price" name="Modal price" type="linear" stroke="#39744a" strokeWidth={2} dot={false} activeDot={{ r: 4 }} connectNulls={false} isAnimationActive={false} />
                </LineChart></ResponsiveContainer>
              </div> : <div className="explorer-chart-state">{payload.chart.reason}</div>}
            </div>

            {loading && <p className="explorer-loading" role="status">Updating selected observations…</p>}
            {!loading && payload.observations.length === 0 ? <div className="explorer-state">No observations match these filters.</div> : <>
              <div className="explorer-table-header"><div><h3>Underlying observations</h3><p>{number(pagination.total_records)} exact-deduplicated records · page {pagination.page} of {pageCount}</p></div>
                <div className="explorer-pagination"><button type="button" disabled={loading || page <= 1} onClick={() => setPage((value) => Math.max(1, value - 1))}>Previous</button><span>{pagination.page} / {pageCount}</span><button type="button" disabled={loading || page >= pageCount} onClick={() => setPage((value) => value + 1)}>Next</button></div>
              </div>
              <div className="explorer-table-wrap"><table className="explorer-table">
                <thead><tr><th scope="col">Arrival date</th><th scope="col">District</th><th scope="col">Market</th><th scope="col">Commodity</th><th scope="col">Variety</th><th scope="col">Grade</th><th scope="col">Minimum</th><th scope="col">Maximum</th><th scope="col">Modal</th><th scope="col">Record status</th><th scope="col">Series screen</th></tr></thead>
                <tbody>{payload.observations.map((row, index) => <tr key={`${row.observation_date}-${row.market}-${row.variety}-${index}`} className={row.conflict_status === 'conflicted' ? 'explorer-conflicted-row' : ''}>
                  <td>{dateLabel(row.observation_date)}</td><td>{row.district || '—'}</td><td>{row.market || '—'}</td><td>{row.commodity || '—'}</td><td>{row.variety || '—'}</td><td>{row.grade || '—'}</td><td>{row.min_price ?? '—'}</td><td>{row.max_price ?? '—'}</td><td>{row.modal_price ?? '—'} <small>{row.price_unit}</small></td>
                  <td><span className={`explorer-record-badge ${row.conflict_status === 'conflicted' ? 'is-conflicted' : ''}`}>{row.conflict_status === 'conflicted' ? `Conflict · ${row.conflict_variant_count} variants` : 'Conflict-free'}</span></td><td>{row.series_qualification === 'historical_visualization_eligible' ? 'Historical eligible' : row.series_qualification === 'historical_visualization_ineligible' ? 'Historical ineligible' : 'Not assessed'}</td>
                </tr>)}</tbody>
              </table></div>
              <p className="explorer-footer-note">Original source price strings and labels are retained. “Historical eligible” describes the exact series screen, not forecasting skill. Conflict variants remain visible and are excluded from the average.</p>
            </>}
          </> : <div className="explorer-state" role="status">Select a research district to load its observations.</div>}
  </section>
}
