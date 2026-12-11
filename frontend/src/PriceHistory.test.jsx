// @vitest-environment jsdom
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const { historyRequest } = vi.hoisted(() => ({ historyRequest: vi.fn() }))

vi.mock('./api.js', () => ({
  getPriceHistory: historyRequest,
  getApiError: (error) => error?.response?.data?.error || { message: error?.message || 'Request failed' },
}))

vi.mock('recharts', async (importOriginal) => {
  const actual = await importOriginal()
  const ReactModule = await import('react')
  return {
    ...actual,
    ResponsiveContainer: ({ children }) => ReactModule.createElement(
      'div', { className: 'responsive-chart-test-double' },
      ReactModule.cloneElement(children, { width: 640, height: 250 }),
    ),
  }
})

import PriceHistory, { getDateRange } from './PriceHistory.jsx'

const series = {
  commodity: 'potato', market: 'Bara Bazar (Posta Bazar)', variety: 'Jyoti',
}

function response(records = [
  { date: '2026-11-20', modal_price: 1200, min_price: 1100, max_price: 1300 },
  { date: '2026-11-22', modal_price: 1250, min_price: 1150, max_price: 1350 },
]) {
  return {
    commodity: 'potato', market: series.market, variety: 'Jyoti', price_unit: 'INR/quintal',
    total_records: records.length, requested_date_range: { start_date: '2025-11-26', end_date: '2026-11-26' },
    latest_observation_date: records.at(-1)?.date ?? null, records,
  }
}

describe('PriceHistory', () => {
  beforeEach(() => {
    historyRequest.mockReset()
    historyRequest.mockResolvedValue(response())
  })

  afterEach(() => cleanup())

  it('renders the three actual historical price series from API observations', async () => {
    const { container } = render(<PriceHistory {...series} />)
    await screen.findByText('2 actual observations')
    expect(screen.getByText('Modal price')).toBeTruthy()
    expect(screen.getByText('Minimum')).toBeTruthy()
    expect(screen.getByText('Maximum')).toBeTruthy()
    expect(container.querySelector('.recharts-line')).toBeTruthy()
    expect(screen.getByText('Each plotted point is an actual observation returned by the cleaned-data API. Missing dates are not filled.')).toBeTruthy()
  })

  it('shows a loading state while the request is pending', () => {
    historyRequest.mockReturnValue(new Promise(() => {}))
    render(<PriceHistory {...series} />)
    expect(screen.getByRole('status', { name: 'Loading price history' })).toBeTruthy()
  })

  it('shows an explicit empty state when the selected range has no observations', async () => {
    historyRequest.mockResolvedValue(response([]))
    render(<PriceHistory {...series} />)
    expect(await screen.findByText('No observations in this period')).toBeTruthy()
    expect(screen.queryByRole('img', { name: /actual historical/i })).toBeNull()
  })

  it('shows an API error and provides a retry action', async () => {
    historyRequest.mockRejectedValue({ response: { data: { error: { code: 'history_unavailable', message: 'Processed history is unavailable.' } } } })
    render(<PriceHistory {...series} />)
    expect(await screen.findByText('Couldn’t load price history')).toBeTruthy()
    expect(screen.getByText('Processed history is unavailable.')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Try again' })).toBeTruthy()
  })

  it('renders the observation table as actual prices distinct from model forecasts', async () => {
    render(<PriceHistory {...series} showTable />)
    expect(await screen.findByRole('heading', { name: 'Historical observations' })).toBeTruthy()
    expect(screen.getAllByText('Actual').length).toBe(2)
    expect(screen.getByRole('columnheader', { name: 'Modal' })).toBeTruthy()
    expect(screen.getByText('₹1,250')).toBeTruthy()
  })

  it('requests a selected preset range and supports a custom date range', async () => {
    render(<PriceHistory {...series} />)
    await waitFor(() => expect(historyRequest).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole('button', { name: 'Last 7 days' }))
    await waitFor(() => expect(historyRequest).toHaveBeenCalledTimes(2))
    const presetRequest = historyRequest.mock.calls[1][0]
    expect(presetRequest.end_date).toMatch(/^\d{4}-\d{2}-\d{2}$/)
    const presetStart = new Date(`${presetRequest.start_date}T00:00:00`)
    const presetEnd = new Date(`${presetRequest.end_date}T00:00:00`)
    expect((presetEnd - presetStart) / 86400000).toBe(6)

    fireEvent.click(screen.getByRole('button', { name: 'Custom' }))
    fireEvent.change(screen.getByLabelText('Start date'), { target: { value: '2026-11-10' } })
    fireEvent.change(screen.getByLabelText('End date'), { target: { value: '2026-11-20' } })
    await waitFor(() => expect(historyRequest).toHaveBeenLastCalledWith(expect.objectContaining({
      commodity: 'potato', market: series.market, variety: 'Jyoti',
      start_date: '2026-11-10', end_date: '2026-11-20',
    }), expect.anything()))
  })

  it('computes the selected date window without timezone drift', () => {
    expect(getDateRange('7d', '', '', new Date(2026, 10, 26))).toEqual({
      start_date: '2026-11-20', end_date: '2026-11-26',
    })
    expect(getDateRange('custom', '', '2026-11-26')).toBeNull()
  })
})
