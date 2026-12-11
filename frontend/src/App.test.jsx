// @vitest-environment jsdom
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'

const { getHealth, getCommodities, getMarkets, getVarieties, getPriceHistory, predictPrice } = vi.hoisted(() => ({
  getHealth: vi.fn(), getCommodities: vi.fn(), getMarkets: vi.fn(), getVarieties: vi.fn(), getPriceHistory: vi.fn(), predictPrice: vi.fn(),
}))

vi.mock('./api.js', () => ({
  getHealth, getCommodities, getMarkets, getVarieties, getPriceHistory, predictPrice,
  getApiError: (error) => error?.response?.data?.error || { message: error?.message || 'Request failed' },
}))

vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal()
  const ReactModule = await import('react')
  return { ...actual, ResponsiveContainer: ({ children }) => ReactModule.createElement('div', null, ReactModule.cloneElement(children, { width: 500, height: 200 })) }
})

import App from './App.jsx'

const history = { records: [{ date: '2026-11-26', modal_price: 1250, min_price: 1200, max_price: 1300 }], total_records: 1 }

describe('Cropwise dashboard navigation and forecast flow', () => {
  beforeEach(() => {
    getHealth.mockReset().mockResolvedValue({ status: 'ok' })
    getCommodities.mockReset().mockResolvedValue(['potato', 'tomato', 'onion'])
    getMarkets.mockReset().mockResolvedValue(['Bara Bazar APMC'])
    getVarieties.mockReset().mockResolvedValue(['Jyoti'])
    getPriceHistory.mockReset().mockResolvedValue(history)
    predictPrice.mockReset().mockResolvedValue({
      status: 'success', commodity: 'potato', market: 'Bara Bazar APMC', variety: 'Jyoti', horizon_days: 1,
      predicted_price: 1260, last_observed_price: 1250, last_observed_date: '2026-11-26',
      forecast_change_percent: 0.8, historical_trend_percent: 4, explanation: 'The 1-day estimate is 0.8% above the last observed modal price. The last observed price was up 4.0% from the prior observation.',
      days_since_last_observation: 1, data_freshness_status: 'fresh', model_type: 'persistence', model_version: 'v1',
    })
  })

  afterEach(() => cleanup())

  it('shows the audience-facing navigation without technical monitoring sections', async () => {
    render(<App />)
    expect(await screen.findByRole('heading', { name: /Understand the Market/i })).toBeTruthy()
    const navigation = within(screen.getByRole('navigation', { name: 'Main navigation' }))
    for (const item of ['Overview', 'Price Forecast', 'Market Prices', 'About Cropwise']) expect(navigation.getByRole('button', { name: new RegExp(item) })).toBeTruthy()
    expect(screen.queryByText('Model performance')).toBeNull()
    expect(screen.queryByText('Refresh & data freshness')).toBeNull()
    expect(screen.queryByText('Model readiness')).toBeNull()
  })

  it('fetches actual overview prices and identifies the exact series', async () => {
    render(<App />)
    expect(await screen.findAllByText('₹1,250')).toHaveLength(3)
    expect(screen.getAllByText(/Bara Bazar APMC/).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/Observed 26 Nov 2026/).length).toBeGreaterThan(0)
  })

  it('marks an older latest observation with a visible freshness warning', async () => {
    const old = new Date(); old.setDate(old.getDate() - 45)
    const oldDate = `${old.getFullYear()}-${String(old.getMonth() + 1).padStart(2, '0')}-${String(old.getDate()).padStart(2, '0')}`
    getPriceHistory.mockResolvedValue({ records: [{ date: oldDate, modal_price: 1250, min_price: 1200, max_price: 1300 }], total_records: 1 })
    render(<App />)
    expect(await screen.findAllByText(/Older observation/)).toHaveLength(3)
    expect(screen.getAllByText(/45 days ago/)).toHaveLength(3)
  })

  it('retains dynamic market and variety selection and submits the prediction API request', async () => {
    render(<App />)
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Price Forecast' }))
    fireEvent.change(await screen.findByLabelText('Commodity'), { target: { value: 'potato' } })
    await waitFor(() => expect(getMarkets).toHaveBeenCalledWith('potato', expect.anything()))
    fireEvent.change(await screen.findByLabelText('Market'), { target: { value: 'Bara Bazar APMC' } })
    await waitFor(() => expect(getVarieties).toHaveBeenCalledWith('potato', 'Bara Bazar APMC', expect.anything()))
    fireEvent.change(await screen.findByLabelText('Variety'), { target: { value: 'Jyoti' } })
    fireEvent.click(screen.getByRole('button', { name: /Predict Crop Price/i }))
    expect(await screen.findByText('1,260')).toBeTruthy()
    expect(predictPrice).toHaveBeenCalledWith({ commodity: 'potato', market: 'Bara Bazar APMC', variety: 'Jyoti', horizon_days: 1 })
    expect(screen.getByText(/Actual market prices may vary/)).toBeTruthy()
    expect(screen.getByText(/The 1-day estimate is 0.8% above/)).toBeTruthy()
  })

  it('offers market prices with API-driven selection and historical actuals', async () => {
    render(<App />)
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main navigation' })).getByRole('button', { name: 'Market Prices' }))
    expect(await screen.findByRole('heading', { name: 'Explore actual mandi observations' })).toBeTruthy()
    fireEvent.change(screen.getByLabelText('Commodity'), { target: { value: 'tomato' } })
    await waitFor(() => expect(getMarkets).toHaveBeenCalledWith('tomato', expect.anything()))
    fireEvent.change(await screen.findByLabelText('Market'), { target: { value: 'Bara Bazar APMC' } })
    await waitFor(() => expect(getVarieties).toHaveBeenCalledWith('tomato', 'Bara Bazar APMC', expect.anything()))
    fireEvent.change(await screen.findByLabelText('Variety'), { target: { value: 'Jyoti' } })
    expect(await screen.findByRole('heading', { name: 'Historical observations' })).toBeTruthy()
    expect(getPriceHistory).toHaveBeenCalledWith(expect.objectContaining({ commodity: 'tomato', market: 'Bara Bazar APMC', variety: 'Jyoti' }), expect.anything())
  })
})
