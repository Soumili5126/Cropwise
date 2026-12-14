import { beforeEach, describe, expect, it, vi } from 'vitest'

const { client, createClient } = vi.hoisted(() => ({
  client: { get: vi.fn(), post: vi.fn() },
  createClient: vi.fn(() => client),
}))

vi.mock('axios', () => ({ default: { create: createClient } }))

import { getApiError, getDataMonitoringSummary, getMarketFreshness, getModelReadiness, getMonitoringMetrics, getMonitoringSummary, getPriceHistory, getResearchApiError, getResearchObservations, getResearchProgress, getResearchReadiness } from './api.js'

describe('API error presentation', () => {
  it('turns unsupported-series responses into a user-facing message', () => {
    const error = { response: { status: 404, data: { error: { code: 'no_historical_observations', message: 'Internal model detail' } } } }
    expect(getApiError(error)).toMatchObject({
      code: 'no_historical_observations',
      message: 'A reliable forecast is currently unavailable for this selected market and variety. No other market or model was substituted.',
      details: [],
    })
  })

  it('does not expose backend exception details for server errors', () => {
    const error = { response: { status: 500, data: { error: { code: 'prediction_error', message: 'Traceback: /private/path/app.py' } } } }
    expect(getApiError(error)).toMatchObject({
      code: 'prediction_error',
      message: 'The forecast service could not complete this request. Please try again later.',
      details: [],
    })
    expect(getApiError(error).message).not.toContain('/private/path')
  })

  it('uses a research-specific safe message for unavailable research artifacts', () => {
    const error = { response: { status: 503, data: { error: { code: 'research_observations_unavailable', message: '/srv/private/research.csv' } } } }
    expect(getResearchApiError(error)).toEqual({
      code: 'research_observations_unavailable',
      message: 'Approved research observations are temporarily unavailable. Please try again.',
    })
    expect(getResearchApiError(error).message).not.toContain('/srv/private')
  })
})

describe('history API client', () => {
  beforeEach(() => {
    client.get.mockReset()
    client.post.mockReset()
  })

  it('requests the Django history endpoint with the selected series and date range', async () => {
    const signal = new AbortController().signal
    const payload = {
      commodity: 'potato', market: 'Bara Bazar (Posta Bazar)', variety: 'Jyoti',
      price_unit: 'INR/quintal', total_records: 1, requested_date_range: { start_date: '2026-11-20', end_date: '2026-11-26' },
      latest_observation_date: '2026-11-22',
      records: [{ date: '2026-11-22', modal_price: 1200, min_price: 1100, max_price: 1300, commodity: 'Potato', market: 'Bara Bazar (Posta Bazar)', variety: 'Jyoti', price_unit: 'INR/quintal' }],
    }
    client.get.mockResolvedValue({ data: { success: true, data: payload } })

    const result = await getPriceHistory({
      commodity: 'potato', market: 'Bara Bazar (Posta Bazar)', variety: 'Jyoti',
      start_date: '2026-11-20', end_date: '2026-11-26',
    }, signal)

    expect(client.get).toHaveBeenCalledWith('/prices/history/', {
      params: {
        commodity: 'potato', market: 'Bara Bazar (Posta Bazar)', variety: 'Jyoti',
        start_date: '2026-11-20', end_date: '2026-11-26',
      },
      signal,
    })
    expect(result).toEqual(payload)
  })
})

describe('monitoring API client', () => {
  beforeEach(() => {
    client.get.mockReset()
    client.post.mockReset()
  })

  it('uses the Django monitoring summary and metrics endpoints with filters', async () => {
    const filters = { commodity: 'potato', horizon_days: 1, start_date: '2026-11-01' }
    client.get.mockResolvedValueOnce({ data: { success: true, data: { total_forecasts: 2 } } })
    client.get.mockResolvedValueOnce({ data: { success: true, data: { metrics: [] } } })
    const signal = new AbortController().signal

    await expect(getMonitoringSummary(filters, signal)).resolves.toEqual({ total_forecasts: 2 })
    await expect(getMonitoringMetrics(filters, signal)).resolves.toEqual({ metrics: [] })
    expect(client.get).toHaveBeenNthCalledWith(1, '/monitoring/summary/', { params: filters, signal })
    expect(client.get).toHaveBeenNthCalledWith(2, '/monitoring/metrics/', { params: filters, signal })
  })
})

describe('data monitoring API client', () => {
  beforeEach(() => {
    client.get.mockReset()
  })

  it('calls summary and market freshness endpoints', async () => {
    const signal = new AbortController().signal
    const summary = { refresh_counts: { failure: 1 } }
    const freshness = { series: [{ Market: 'Market A APMC' }] }
    client.get.mockResolvedValueOnce({ data: { success: true, data: summary } })
    client.get.mockResolvedValueOnce({ data: { success: true, data: freshness } })
    await expect(getDataMonitoringSummary(signal)).resolves.toEqual(summary)
    await expect(getMarketFreshness({}, signal)).resolves.toEqual(freshness)
    expect(client.get).toHaveBeenNthCalledWith(1, '/data-monitoring/summary/', { signal })
    expect(client.get).toHaveBeenNthCalledWith(2, '/data-monitoring/market-freshness/', { params: {}, signal })
  })

  it('calls the exact-series model readiness endpoint', async () => {
    const signal = new AbortController().signal
    const readiness = { series: [{ Market: 'Market A APMC', Readiness_Status: 'Eligible for experimental evaluation' }] }
    client.get.mockResolvedValue({ data: { success: true, data: readiness } })
    await expect(getModelReadiness(signal)).resolves.toEqual(readiness)
    expect(client.get).toHaveBeenCalledWith('/data-monitoring/model-readiness/', { signal })
  })
})

describe('research progress API client', () => {
  beforeEach(() => client.get.mockReset())

  it('fetches the curated read-only research summary endpoint', async () => {
    const signal = new AbortController().signal
    const summary = { pilots: [{ district: 'Nadia' }], benchmark: null }
    client.get.mockResolvedValue({ data: { success: true, data: summary } })
    await expect(getResearchProgress(signal)).resolves.toEqual(summary)
    expect(client.get).toHaveBeenCalledWith('/research/progress/', { signal })
  })

  it('fetches the separate research readiness assessment endpoint', async () => {
    const signal = new AbortController().signal
    const assessment = { districts: [{ district: 'Hooghly', series: [] }] }
    client.get.mockResolvedValue({ data: { success: true, data: assessment } })
    await expect(getResearchReadiness(signal)).resolves.toEqual(assessment)
    expect(client.get).toHaveBeenCalledWith('/research/readiness/', { signal })
  })

  it('requests district observations with exact filters and pagination', async () => {
    const signal = new AbortController().signal
    const filters = { district: 'Hooghly', commodity: 'Onion', market: 'Champadanga APMC', variety: 'Nasik', page: 2, page_size: 50 }
    const observations = { district: 'Hooghly', observations: [{ market: 'Champadanga APMC', variety: 'Nasik' }] }
    client.get.mockResolvedValue({ data: { success: true, data: observations } })
    await expect(getResearchObservations(filters, signal)).resolves.toEqual(observations)
    expect(client.get).toHaveBeenCalledWith('/research/observations/', { params: filters, signal })
  })
})
