import { lazy, Suspense, useEffect, useState } from 'react'
import { getApiError, getMarkets, getVarieties } from './api.js'

const PriceHistory = lazy(() => import('./PriceHistory.jsx'))

function Select({ id, label, value, options, placeholder, disabled, onChange }) {
  return <label className="market-select-field" htmlFor={id}>{label}<select id={id} value={value} disabled={disabled} onChange={onChange}><option value="">{placeholder}</option>{options.map((option) => <option key={option} value={option}>{option}</option>)}</select></label>
}

export default function MarketPricesPage({ commodities }) {
  const [commodity, setCommodity] = useState('')
  const [markets, setMarkets] = useState([])
  const [market, setMarket] = useState('')
  const [varieties, setVarieties] = useState([])
  const [variety, setVariety] = useState('')
  const [loading, setLoading] = useState({ markets: false, varieties: false })
  const [error, setError] = useState(null)

  useEffect(() => {
    setMarkets([]); setMarket(''); setVarieties([]); setVariety(''); setError(null)
    if (!commodity) return undefined
    const controller = new AbortController(); setLoading((current) => ({ ...current, markets: true }))
    getMarkets(commodity, controller.signal).then((items) => { setMarkets(items); if (!items.length) setError({ message: 'No markets are available for this commodity.' }) })
      .catch((reason) => { if (reason.code !== 'ERR_CANCELED') setError(getApiError(reason)) })
      .finally(() => { if (!controller.signal.aborted) setLoading((current) => ({ ...current, markets: false })) })
    return () => controller.abort()
  }, [commodity])

  useEffect(() => {
    setVarieties([]); setVariety(''); setError(null)
    if (!commodity || !market) return undefined
    const controller = new AbortController(); setLoading((current) => ({ ...current, varieties: true }))
    getVarieties(commodity, market, controller.signal).then((items) => { setVarieties(items); if (!items.length) setError({ message: 'No varieties are available for this exact market label.' }) })
      .catch((reason) => { if (reason.code !== 'ERR_CANCELED') setError(getApiError(reason)) })
      .finally(() => { if (!controller.signal.aborted) setLoading((current) => ({ ...current, varieties: false })) })
    return () => controller.abort()
  }, [commodity, market])

  return <>
    <section className="page-heading"><p className="eyebrow">MARKET PRICES</p><h1>Explore actual mandi observations</h1><p>Review modal, minimum and maximum prices for one exact market and variety.</p></section>
    <section className="market-series-panel panel">
      <div className="market-series-heading"><div><p className="eyebrow">SELECT A SERIES</p><h2>Market and commodity</h2></div><span className="exact-label">Exact labels stay separate</span></div>
      <div className="market-selector-grid">
        <Select id="history-commodity" label="Commodity" value={commodity} options={commodities} placeholder="Select a crop" onChange={(event) => { setCommodity(event.target.value); setError(null) }} />
        <Select id="history-market" label="Market" value={market} options={markets} placeholder={loading.markets ? 'Loading markets…' : 'Select a market'} disabled={!commodity || loading.markets} onChange={(event) => { setMarket(event.target.value); setError(null) }} />
        <Select id="history-variety" label="Variety" value={variety} options={varieties} placeholder={loading.varieties ? 'Loading varieties…' : 'Select a variety'} disabled={!market || loading.varieties} onChange={(event) => { setVariety(event.target.value); setError(null) }} />
      </div>
      {error && <div className="market-catalog-error" role="alert">{error.message}</div>}
    </section>
    <section className="market-chart-panel panel"><div className="section-heading"><div><p className="eyebrow">HISTORICAL SERIES</p><h2>Price movement</h2></div>{market && variety && <span className="history-series-tag">{market} · {variety}</span>}</div>
      <Suspense fallback={<div className="chart-loading" role="status">Loading historical chart…</div>}><PriceHistory commodity={commodity} market={market} variety={variety} showTable /></Suspense>
    </section>
  </>
}
