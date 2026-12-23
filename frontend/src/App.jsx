import { lazy, Suspense, useEffect, useState } from 'react'
import { getApiError, getCommodities, getHealth, getMarkets, getPriceHistory, getVarieties, predictPrice } from './api.js'

const PriceHistory = lazy(() => import('./PriceHistory.jsx'))
const MarketPricesPage = lazy(() => import('./MarketPricesPage.jsx'))
const ResearchProgressPage = lazy(() => import('./ResearchProgressPage.jsx'))

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: 'overview' },
  { id: 'forecast', label: 'Price Forecast', icon: 'forecast' },
  { id: 'markets', label: 'Market Prices', icon: 'chart' },
  { id: 'research', label: 'Research Progress', icon: 'research' },
  { id: 'about', label: 'About Cropwise', icon: 'leaf' },
]

function Icon({ name, size = 20, strokeWidth = 1.8 }) {
  const common = { width: size, height: size, viewBox: '0 0 24 24', fill: 'none', stroke: 'currentColor', strokeWidth, strokeLinecap: 'round', strokeLinejoin: 'round', 'aria-hidden': true }
  const paths = {
    leaf: <><path d="M20.8 3.2C12.4 2.8 5.5 5.2 4.2 11.1 3.2 15.5 6.2 18.4 9.8 17.7 16 16.5 19.8 10.2 20.8 3.2Z" /><path d="M3.2 21c2.6-5.2 6.2-8.5 12.3-11.7" /></>,
    overview: <><rect x="3" y="3" width="7" height="7" rx="1.5" /><rect x="14" y="3" width="7" height="7" rx="1.5" /><rect x="3" y="14" width="7" height="7" rx="1.5" /><rect x="14" y="14" width="7" height="7" rx="1.5" /></>,
    forecast: <><path d="M12 21v-9" /><path d="M12 12c0-4.6-2.5-7-7-7 0 4.5 2.3 7 7 7Z" /><path d="M12 15c0-4.4 2.4-6.8 7-6.8 0 4.5-2.4 6.8-7 6.8Z" /></>,
    chart: <><path d="M4 19V5" /><path d="M4 19h17" /><path d="m7 15 4-4 3 2 5-6" /><path d="M16 7h3v3" /></>,
    research: <><circle cx="8" cy="8" r="4" /><circle cx="16" cy="8" r="4" /><path d="M2.5 20c.5-3.5 2.3-5.2 5.5-5.2" /><path d="M21.5 20c-.5-3.5-2.3-5.2-5.5-5.2" /><path d="M8 20c.3-4.4 1.7-6.6 4-6.6s3.7 2.2 4 6.6" /></>,
    arrow: <><path d="M7 17 17 7" /><path d="M8 7h9v9" /></>,
    chevron: <path d="m7 10 5 5 5-5" />,
    alert: <><path d="M10.3 3.9 2.7 17a2 2 0 0 0 1.7 3h15.2a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0Z" /><path d="M12 9v4" /><path d="M12 17h.01" /></>,
    pin: <><path d="M20 10c0 5-8 11-8 11S4 15 4 10a8 8 0 1 1 16 0Z" /><circle cx="12" cy="10" r="2.5" /></>,
    menu: <><path d="M4 6h16" /><path d="M4 12h16" /><path d="M4 18h16" /></>,
    close: <><path d="m6 6 12 12" /><path d="M18 6 6 18" /></>,
  }
  return <svg {...common}>{paths[name]}</svg>
}

function formatPrice(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  return new Intl.NumberFormat('en-IN', { maximumFractionDigits: 2 }).format(Number(value))
}

function formatDate(value) {
  if (!value) return '—'
  const date = new Date(`${value}T00:00:00`)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleDateString('en-IN', { day: 'numeric', month: 'short', year: 'numeric' })
}

function targetDate(value, horizonDays) {
  if (!value || !Number.isInteger(Number(horizonDays))) return '—'
  const [year, month, day] = value.split('-').map(Number)
  const target = new Date(year, month - 1, day)
  if (Number.isNaN(target.getTime())) return '—'
  target.setDate(target.getDate() + Number(horizonDays))
  return formatDate(`${target.getFullYear()}-${String(target.getMonth() + 1).padStart(2, '0')}-${String(target.getDate()).padStart(2, '0')}`)
}

function daysSince(value) {
  if (!value) return null
  const observed = new Date(`${value}T00:00:00`)
  if (Number.isNaN(observed.getTime())) return null
  const today = new Date(); today.setHours(0, 0, 0, 0)
  return Math.max(0, Math.floor((today - observed) / 86400000))
}

function SelectField({ id, label, value, onChange, options, placeholder, disabled, loading }) {
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className={`select-wrap ${disabled ? 'is-disabled' : ''}`}>
        <select id={id} value={value} onChange={onChange} disabled={disabled} aria-busy={loading}>
          <option value="">{loading ? `Loading ${label.toLowerCase()}…` : placeholder}</option>
          {options.map((option) => <option key={option} value={option}>{option}</option>)}
        </select>
        {loading ? <span className="select-spinner" aria-hidden="true" /> : <Icon name="chevron" size={17} />}
      </div>
    </div>
  )
}

function ErrorNotice({ error, onRetry }) {
  if (!error) return null
  return <div className="inline-error" role="alert"><Icon name="alert" size={18} /><span>{error.message}</span>{onRetry && <button className="text-button" type="button" onClick={onRetry}>Try again</button>}</div>
}

function ResultPanel({ result }) {
  if (!result) return (
    <div className="result-empty" aria-live="polite">
      <span className="empty-icon"><Icon name="forecast" size={25} /></span>
      <p className="eyebrow">YOUR FORECAST</p><h3>Ready when you are</h3>
      <p>Choose a crop, market and variety to see an estimate based on available mandi observations.</p>
    </div>
  )

  const stale = result.status === 'stale_data' || result.data_freshness_status === 'stale'
  const confirmedFresh = result.status === 'success' && result.data_freshness_status === 'fresh'
  const freshnessLabel = stale ? 'Stale data' : confirmedFresh ? 'Recent observation' : 'Freshness unconfirmed'
  return (
    <div className="result-content" aria-live="polite">
      {stale ? <div className="freshness-banner stale-banner" role="alert"><Icon name="alert" size={20} /><div><strong>This forecast uses an older observation</strong><p>{result.stale_data_warning || `The last observation is ${result.days_since_last_observation} days old.`}</p></div></div>
        : !confirmedFresh ? <div className="freshness-banner unknown-banner" role="status"><Icon name="alert" size={20} /><div><strong>Data freshness could not be confirmed</strong><p>Check the observation date before relying on this estimate.</p></div></div> : null}
      {result.model_type === 'persistence' && <div className="freshness-banner unknown-banner" role="status"><div><strong>Last observed price baseline</strong><p>This estimate carries forward the latest observed price for this market and variety.</p></div></div>}
      <div className={`prediction-price-card ${stale ? 'prediction-is-stale' : ''}`}>
        <div className="price-topline"><span>Predicted modal price <span className="forecast-origin">ESTIMATE</span></span><span className={`freshness-pill ${stale ? 'pill-stale' : confirmedFresh ? 'pill-fresh' : 'pill-unknown'}`}>{freshnessLabel}</span></div>
        <div className="predicted-price"><span className="rupee">₹</span>{formatPrice(result.predicted_price)}</div>
        <div className="price-unit">INR per quintal</div>
        <div className="prediction-context"><span>{result.commodity}</span><i /><span>{result.market}</span><i /><span>{result.variety}</span></div>
      </div>
      <div className="result-detail-grid">
        <div className="detail-card"><span>Last observed price</span><strong>₹{formatPrice(result.last_observed_price)}</strong><small>INR per quintal</small></div>
        <div className="detail-card"><span>Last observed</span><strong>{formatDate(result.last_observed_date)}</strong><small>{result.days_since_last_observation ?? '—'} days ago</small></div>
        <div className="detail-card"><span>Expected target date</span><strong>{targetDate(result.last_observed_date, result.horizon_days)}</strong><small>Calendar days after last observation</small></div>
        <div className="detail-card"><span>Change vs observed</span><strong>{Number(result.forecast_change_percent) > 0 ? '+' : ''}{formatPrice(result.forecast_change_percent)}%</strong><small>Compared with last modal price</small></div>
        <div className="detail-card"><span>Forecast horizon</span><strong>{result.horizon_days} day{result.horizon_days === 1 ? '' : 's'}</strong><small>From latest observation</small></div>
        <div className="detail-card"><span>Model version</span><strong className="model-name">{result.model_version}</strong><small>{result.model_type}</small></div>
      </div>
      {result.explanation && <p className="forecast-explanation"><strong>Price context</strong>{result.explanation}</p>}
      <p className="forecast-disclaimer">This is an estimated price based on available historical mandi observations. Actual market prices may vary.</p>
    </div>
  )
}

function CropArt({ crop }) {
  const art = {
    potato: <><ellipse cx="44" cy="47" rx="25" ry="18" fill="#c9945d" /><ellipse cx="41" cy="42" rx="2" ry="1.4" fill="#815b39" /><ellipse cx="53" cy="50" rx="2" ry="1.4" fill="#815b39" /><ellipse cx="34" cy="51" rx="1.8" ry="1.2" fill="#815b39" /></>,
    tomato: <><path d="M45 23c-13-7-24 2-24 18 0 14 10 23 24 23s24-9 24-23c0-16-12-25-24-18Z" fill="#d85f43" /><path d="m45 25 3-9 4 8 9-3-6 8-10-4-8 4-5-8 10 4Z" fill="#44744e" /></>,
    onion: <><path d="M45 19c-1 9-20 12-20 30 0 13 8 21 20 21s20-8 20-21c0-18-19-21-20-30Z" fill="#b87783" /><path d="M45 19c-1 9-20 12-20 30 0 13 8 21 20 21" fill="none" stroke="#e5b8b8" strokeWidth="2" /><path d="M45 19c4-7 10-9 16-8" fill="none" stroke="#65815d" strokeWidth="3" strokeLinecap="round" /></>,
  }
  return <svg className={`crop-art crop-art-${crop}`} viewBox="0 0 90 82" fill="none" aria-hidden="true">{art[crop]}<ellipse cx="45" cy="70" rx="32" ry="4" fill="#6d8360" opacity=".14" /></svg>
}

function LatestCropCards({ commodities, onForecast }) {
  const [latest, setLatest] = useState({})
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    if (!commodities.length) { setLoading(false); return undefined }
    const controller = new AbortController()
    setLoading(true); setFailed(false)
    Promise.all(commodities.map(async (commodity) => {
      const markets = await getMarkets(commodity, controller.signal)
      const series = await Promise.all(markets.map(async (market) => {
        const varieties = await getVarieties(commodity, market, controller.signal)
        return Promise.all(varieties.map(async (variety) => {
          const history = await getPriceHistory({ commodity, market, variety }, controller.signal)
          const records = history.records || []
          return records.length ? { commodity, market, variety, observation: records[records.length - 1] } : null
        }))
      }))
      const candidates = series.flat(2).filter(Boolean).sort((a, b) => b.observation.date.localeCompare(a.observation.date))
      return [commodity, candidates[0] || null]
    })).then((entries) => setLatest(Object.fromEntries(entries))).catch((error) => {
      if (error.code !== 'ERR_CANCELED') { setFailed(true); setLatest({}) }
    }).finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [commodities])

  return <div className="commodity-grid">
    {commodities.map((commodity) => {
      const value = latest[commodity]
      const age = value ? daysSince(value.observation.date) : null
      const stale = age !== null && age > 30
      const title = commodity.charAt(0).toUpperCase() + commodity.slice(1)
      return <article className="commodity-card" key={commodity}>
        <div className={`commodity-visual visual-${commodity}`}><span className="commodity-tag">Kolkata mandi</span><CropArt crop={commodity} /></div>
        <div className="commodity-card-body"><div className="commodity-card-title"><h3>{title}</h3><span className="commodity-symbol">{commodity === 'potato' ? '01' : commodity === 'tomato' ? '02' : '03'}</span></div>
          {loading ? <div className="commodity-price-loading" role="status">Loading latest observation…</div> : value ? <><div className="commodity-price">₹{formatPrice(value.observation.modal_price)}<small> / quintal</small></div><p className="commodity-date">Observed {formatDate(value.observation.date)}</p>{stale && <p className="commodity-stale-warning" role="status"><Icon name="alert" size={13} /> Older observation · {age} days ago</p>}<p className="commodity-series">{value.market} <span>·</span> {value.variety}</p></> : <p className="commodity-date">{failed ? 'Latest price unavailable right now.' : 'No observations available.'}</p>}
          <button className="commodity-action" type="button" onClick={() => onForecast(commodity)}>View forecast <Icon name="arrow" size={16} /></button>
        </div>
      </article>
    })}
    {!commodities.length && <div className="empty-catalog">Commodity options will appear when the API is available.</div>}
  </div>
}

function OverviewPage({ commodities, onForecast }) {
  return <>
    <section className="welcome-hero">
      <div className="welcome-copy"><p className="eyebrow">KOLKATA DISTRICT · WEST BENGAL</p><h1>Understand the Market.<br /><em>Plan with Confidence.</em></h1><p>Explore mandi prices and AI-powered crop price forecasts.</p><button className="primary-action" type="button" onClick={() => onForecast(commodities[0] || '')}>Explore Price Forecast <Icon name="arrow" size={18} /></button></div>
      <div className="welcome-art" aria-hidden="true"><div className="welcome-sun" /><div className="welcome-field field-back" /><div className="welcome-field field-front" /><div className="welcome-stem stem-a" /><div className="welcome-stem stem-b" /><div className="welcome-stem stem-c" /><div className="welcome-art-caption">LOCAL MARKET<br />INTELLIGENCE</div></div>
    </section>
    <section className="overview-section"><div className="section-heading"><div><p className="eyebrow">TODAY’S MARKET SNAPSHOT</p><h2>Explore commodities</h2></div><span>Latest observed prices · INR / quintal</span></div><LatestCropCards commodities={commodities} onForecast={onForecast} /></section>
  </>
}

function ForecastPage(props) {
  const { apiState, checkHealth, commodities, commodity, setCommodity, market, setMarket, markets, variety, setVariety, varieties, horizon, setHorizon, loading, catalogError, predictionError, result, canPredict, handlePrediction } = props
  const resetResult = () => { props.setResult(null); props.setPredictionError(null) }
  return <>
    <PageHeading kicker="PRICE FORECAST" title="Plan ahead with a market estimate" description="Choose an exact crop, market and variety to view a forecast grounded in local observations." />
    <div className="dashboard-grid">
      <section className="panel form-panel" aria-labelledby="form-title">
        <div className="panel-heading"><div className="panel-icon"><Icon name="forecast" size={20} /></div><div><p className="eyebrow">FORECAST SETUP</p><h2 id="form-title">Configure your forecast</h2></div><span className="step-label">01 <span>/ 02</span></span></div>
        {catalogError && <ErrorNotice error={catalogError} onRetry={() => window.location.reload()} />}
        {apiState === 'offline' && <ErrorNotice error={{ message: 'The Django API is not responding. Check the backend connection.' }} onRetry={checkHealth} />}
        <form className="forecast-form" onSubmit={handlePrediction}>
          <SelectField id="commodity" label="Commodity" value={commodity} onChange={(event) => { setCommodity(event.target.value); setMarket(''); setVariety(''); resetResult() }} options={commodities} placeholder="Select a crop" disabled={loading.commodities || apiState === 'offline'} loading={loading.commodities} />
          <SelectField id="market" label="Market" value={market} onChange={(event) => { setMarket(event.target.value); setVariety(''); resetResult() }} options={markets} placeholder={commodity ? 'Select a market' : 'Choose a commodity first'} disabled={!commodity || loading.markets || !markets.length} loading={loading.markets} />
          <SelectField id="variety" label="Variety" value={variety} onChange={(event) => { setVariety(event.target.value); resetResult() }} options={varieties} placeholder={market ? 'Select a variety' : 'Choose a market first'} disabled={!market || loading.varieties || !varieties.length} loading={loading.varieties} />
          <fieldset className="horizon-fieldset"><legend>Forecast horizon</legend><div className="horizon-options">
            <label className={horizon === '1' ? 'horizon-option selected' : 'horizon-option'}><input type="radio" name="horizon" value="1" checked={horizon === '1'} onChange={(event) => { setHorizon(event.target.value); resetResult() }} /><span className="horizon-number">01</span><span className="horizon-copy"><strong>1 Day</strong><small>Next day</small></span><span className="radio-indicator" /></label>
            <label className={horizon === '7' ? 'horizon-option selected' : 'horizon-option'}><input type="radio" name="horizon" value="7" checked={horizon === '7'} onChange={(event) => { setHorizon(event.target.value); resetResult() }} /><span className="horizon-number">07</span><span className="horizon-copy"><strong>7 Days</strong><small>Weekly outlook</small></span><span className="radio-indicator" /></label>
          </div></fieldset>
          {predictionError && <ErrorNotice error={predictionError} />}
          <button className="predict-button" type="submit" disabled={!canPredict}>{loading.prediction ? <><span className="button-spinner" /> Preparing estimate…</> : <>Predict Crop Price <Icon name="arrow" size={18} /></>}</button>
          <p className="form-footnote"><span className="footnote-dot" /> Uses the latest available observation for this exact market and variety.</p>
        </form>
      </section>
      <section className="panel results-panel" aria-labelledby="result-title"><div className="panel-heading result-heading"><div className="panel-icon result-panel-icon"><Icon name="chart" size={20} /></div><div><p className="eyebrow">MARKET OUTLOOK</p><h2 id="result-title">Your price estimate</h2></div>{result && <span className="result-horizon-tag">{result.horizon_days} DAY</span>}</div><ResultPanel result={result} /></section>
    </div>
    <section className="forecast-history panel"><div className="section-heading"><div><p className="eyebrow">ACTUAL MARKET OBSERVATIONS</p><h2>Recent price history</h2></div>{commodity && market && variety && <span className="history-series-tag">{market} · {variety}</span>}</div><Suspense fallback={<div className="chart-loading" role="status">Loading price history…</div>}><PriceHistory commodity={commodity} market={market} variety={variety} compact /></Suspense></section>
  </>
}

function PageHeading({ kicker, title, description }) {
  return <section className="page-heading"><p className="eyebrow">{kicker}</p><h1>{title}</h1><p>{description}</p></section>
}

function AboutPage() {
  return <><PageHeading kicker="ABOUT CROPWISE" title="Market context for better decisions" description="A research-led agricultural price intelligence project for exploring local mandi observations and short-horizon estimates." />
    <section className="about-grid">
      <article className="about-card about-primary"><span className="about-icon"><Icon name="leaf" size={22} /></span><p className="eyebrow">THE PROJECT</p><h2>Wholesale price context for local decisions.</h2><p>Cropwise explores how historical wholesale market observations can help farmers, traders, researchers and agricultural planners understand recent price context in West Bengal.</p></article>
      <article className="about-card"><span className="about-icon"><Icon name="chart" size={22} /></span><h3>Current application scope</h3><p>Potato, Tomato and Onion observations from Kolkata district. The interface provides 1-day and 7-day horizons where the exact market/variety series is supported by the registered strategy and available data.</p></article>
      <article className="about-card"><span className="about-icon"><Icon name="pin" size={22} /></span><h3>Data source</h3><p>Market observations are collected from the Government of India Open Government Data platform (Data.gov.in) and retained as exact market and variety labels. Research uses separately documented source datasets.</p></article>
      <article className="about-card"><span className="about-icon"><Icon name="forecast" size={22} /></span><h3>How estimates are produced</h3><p>The prediction service reads cleaned historical observations and uses the strategy selected in a local model registry. Current strategies include persistence and one registered XGBoost model. Models and choices remain provisional.</p></article>
      <article className="about-card"><span className="about-icon"><Icon name="overview" size={22} /></span><h3>Technology</h3><p>Python, pandas and NumPy support data processing and modeling; Django REST Framework exposes read-only catalogs, prices and forecast requests; React presents the application.</p></article>
      <article className="about-card"><span className="about-icon"><Icon name="alert" size={22} /></span><h3>Limitations and responsible use</h3><p>Coverage can be sparse or stale, labels may represent distinct markets, and unsupported series remain unavailable. Forecasts are decision-support estimates, not guaranteed future prices, financial advice or a substitute for local market verification.</p></article>
    </section>
  </>
}

export default function App() {
  const [apiState, setApiState] = useState('checking')
  const [page, setPage] = useState('overview')
  const [commodities, setCommodities] = useState([])
  const [commodity, setCommodity] = useState('')
  const [markets, setMarkets] = useState([])
  const [market, setMarket] = useState('')
  const [varieties, setVarieties] = useState([])
  const [variety, setVariety] = useState('')
  const [horizon, setHorizon] = useState('1')
  const [loading, setLoading] = useState({ commodities: true, markets: false, varieties: false, prediction: false })
  const [catalogError, setCatalogError] = useState(null)
  const [predictionError, setPredictionError] = useState(null)
  const [result, setResult] = useState(null)
  const [sidebarOpen, setSidebarOpen] = useState(false)

  const checkHealth = async () => {
    setApiState('checking')
    try { await getHealth(); setApiState('online') } catch { setApiState('offline') }
  }

  useEffect(() => {
    const controller = new AbortController()
    getHealth(controller.signal).then(() => setApiState('online')).catch((error) => { if (error.code !== 'ERR_CANCELED') setApiState('offline') })
    getCommodities(controller.signal).then((values) => {
      setCommodities(values); setCatalogError(values.length ? null : { message: 'No supported commodities are currently available.' }); setLoading((current) => ({ ...current, commodities: false }))
    }).catch((error) => { if (error.code !== 'ERR_CANCELED') { setCatalogError(getApiError(error)); setLoading((current) => ({ ...current, commodities: false })) } })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    setMarkets([]); setMarket(''); setVarieties([]); setVariety(''); setResult(null); setPredictionError(null)
    if (!commodity) return undefined
    const controller = new AbortController(); setLoading((current) => ({ ...current, markets: true })); setCatalogError(null)
    getMarkets(commodity, controller.signal).then((values) => { setMarkets(values); if (!values.length) setCatalogError({ message: 'No markets are available for this crop.' }) })
      .catch((error) => { if (error.code !== 'ERR_CANCELED') setCatalogError(getApiError(error)) })
      .finally(() => { if (!controller.signal.aborted) setLoading((current) => ({ ...current, markets: false })) })
    return () => controller.abort()
  }, [commodity])

  useEffect(() => {
    setVarieties([]); setVariety(''); setResult(null); setPredictionError(null)
    if (!commodity || !market) return undefined
    const controller = new AbortController(); setLoading((current) => ({ ...current, varieties: true })); setCatalogError(null)
    getVarieties(commodity, market, controller.signal).then((values) => { setVarieties(values); if (!values.length) setCatalogError({ message: 'No varieties are available for this exact market label.' }) })
      .catch((error) => { if (error.code !== 'ERR_CANCELED') setCatalogError(getApiError(error)) })
      .finally(() => { if (!controller.signal.aborted) setLoading((current) => ({ ...current, varieties: false })) })
    return () => controller.abort()
  }, [commodity, market])

  const handlePrediction = async (event) => {
    event.preventDefault(); setPredictionError(null); setResult(null); setLoading((current) => ({ ...current, prediction: true }))
    try { setResult(await predictPrice({ commodity, market, variety, horizon_days: Number(horizon) })) }
    catch (error) { setPredictionError(getApiError(error)) }
    finally { setLoading((current) => ({ ...current, prediction: false })) }
  }

  const canPredict = Boolean(commodity && market && variety && apiState === 'online' && !loading.prediction)
  const goToForecast = (crop) => { if (crop) setCommodity(crop); setPage('forecast') }
  const pageName = NAV_ITEMS.find((item) => item.id === page)?.label || 'Overview'

  return <div className="app-shell">
    {sidebarOpen && <div className="sidebar-overlay" onClick={() => setSidebarOpen(false)} aria-hidden="true" />}
    <aside className={`sidebar ${sidebarOpen ? 'open' : ''}`} id="sidebar">
      <button type="button" className="brand-lockup" onClick={() => { setPage('overview'); setSidebarOpen(false) }} aria-label="Cropwise overview"><span className="brand-mark"><Icon name="leaf" size={23} /></span><span><strong>Cropwise</strong><small>By Webguru Infosystems</small></span></button>
      <p className="side-section-label">WORKSPACE</p>
      <nav className="side-nav" aria-label="Main navigation">{NAV_ITEMS.map((item) => <button key={item.id} type="button" className={`nav-item ${page === item.id ? 'active' : ''}`} aria-current={page === item.id ? 'page' : undefined} onClick={() => { setPage(item.id); setSidebarOpen(false) }}><span className="nav-dot"><Icon name={item.icon} size={18} /></span><span>{item.label}</span>{page === item.id && <span className="nav-arrow">›</span>}</button>)}</nav>
      <div className="sidebar-note"><span className="note-icon"><Icon name="pin" size={17} /></span><div><strong>Kolkata District</strong><span>West Bengal, India</span></div></div>
      <div className="sidebar-bottom"><span className="leaf-line"><Icon name="leaf" size={17} /> Cropwise price intelligence</span><span>Crop Price Prediction · v1.0</span></div>
    </aside>
    <main className="main-content">
      <header className="topbar">
        <div className="mobile-brand">
          <span className="brand-mark">
            <Icon name="leaf" size={20} />
          </span>
          <strong>Cropwise</strong>
        </div>
        <nav className="breadcrumb" aria-label="Breadcrumb"><button type="button" onClick={() => setPage('overview')}>Cropwise</button> <span aria-hidden="true">/</span> <span aria-current="page" className="breadcrumb-current">{pageName}</span></nav>
        <button type="button" className="mobile-menu-button" onClick={() => setSidebarOpen((open) => !open)} aria-expanded={sidebarOpen} aria-controls="sidebar" aria-label={sidebarOpen ? 'Close menu' : 'Open menu'}><Icon name={sidebarOpen ? 'close' : 'menu'} size={20} /></button>
      </header>
      {page === 'overview' && <OverviewPage commodities={commodities} onForecast={goToForecast} />}
      {page === 'forecast' && <ForecastPage {...{ apiState, checkHealth, commodities, commodity, setCommodity, market, setMarket, markets, variety, setVariety, varieties, horizon, setHorizon, loading, catalogError, predictionError, result, setResult, setPredictionError, canPredict, handlePrediction }} />}
      {page === 'markets' && <Suspense fallback={<section className="panel loading-page" role="status">Loading market price tools…</section>}><MarketPricesPage commodities={commodities} /></Suspense>}
      {page === 'research' && <Suspense fallback={<section className="panel loading-page" role="status">Loading research dashboard…</section>}><ResearchProgressPage /></Suspense>}
      {page === 'about' && <AboutPage />}
      <footer className="page-footer"><span><strong>Cropwise</strong><span className="footer-separator">·</span>Price Intelligence</span><span>{page === 'research' ? 'West Bengal research pilots' : 'Kolkata District, West Bengal'} <span className="footer-separator">·</span> INR / quintal</span></footer>
    </main>
  </div>
}
