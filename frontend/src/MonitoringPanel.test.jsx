// @vitest-environment jsdom
import React from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const { summaryRequest, metricsRequest } = vi.hoisted(() => ({
  summaryRequest: vi.fn(), metricsRequest: vi.fn(),
}))

vi.mock('./api.js', () => ({
  getMonitoringSummary: summaryRequest,
  getMonitoringMetrics: metricsRequest,
  getApiError: (error) => error?.response?.data?.error || { message: error?.message || 'Request failed' },
}))

import MonitoringPanel from './MonitoringPanel.jsx'

const summary = { total_forecasts: 2, evaluated_forecasts: 1, pending_forecasts: 1, not_evaluable_forecasts: 0 }
const metrics = [{
  commodity: 'potato', market: 'Main Market', variety: 'Jyoti', horizon_days: 1,
  model_type: 'persistence', model_version: 'v1', evaluated_forecasts: 1,
  mae: 12, rmse: 12, mape: 2, baseline_comparison: { mae: 12, rmse: 12, mape: 2 },
}]

describe('MonitoringPanel', () => {
  beforeEach(() => {
    summaryRequest.mockReset().mockResolvedValue(summary)
    metricsRequest.mockReset().mockResolvedValue({ metrics })
  })
  afterEach(() => cleanup())

  it('loads API monitoring results and shows baseline comparison', async () => {
    render(<MonitoringPanel />)
    expect(await screen.findByText('Model performance')).toBeTruthy()
    expect(await screen.findByText('Main Market')).toBeTruthy()
    expect(screen.getAllByText('12')).toHaveLength(2)
    expect(screen.getByText('12 / 12 / 2%')).toBeTruthy()
    expect(metricsRequest).toHaveBeenCalledWith({}, expect.any(AbortSignal))
  })

  it('shows a loading state while the API is pending', () => {
    summaryRequest.mockReturnValue(new Promise(() => {}))
    metricsRequest.mockReturnValue(new Promise(() => {}))
    render(<MonitoringPanel />)
    expect(screen.getByRole('status').textContent).toContain('Loading monitoring data')
  })

  it('shows an empty state when no forecasts were recorded', async () => {
    summaryRequest.mockResolvedValue({ total_forecasts: 0, evaluated_forecasts: 0, pending_forecasts: 0, not_evaluable_forecasts: 0 })
    metricsRequest.mockResolvedValue({ metrics: [] })
    render(<MonitoringPanel />)
    expect(await screen.findByText('No forecasts recorded yet')).toBeTruthy()
  })

  it('shows an error and retry control when requests fail', async () => {
    summaryRequest.mockRejectedValue({ response: { data: { error: { message: 'Monitoring unavailable' } } } })
    render(<MonitoringPanel />)
    expect(await screen.findByText('Couldn’t load monitoring data')).toBeTruthy()
    expect(screen.getByText('Monitoring unavailable')).toBeTruthy()
    summaryRequest.mockResolvedValue(summary)
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Main Market')).toBeTruthy()
  })

  it('applies crop, horizon and target date filters to both endpoints', async () => {
    render(<MonitoringPanel />)
    await screen.findByText('Main Market')
    fireEvent.change(screen.getByLabelText('Filter monitoring by crop'), { target: { value: 'onion' } })
    fireEvent.change(screen.getByLabelText('Filter monitoring by horizon'), { target: { value: '7' } })
    fireEvent.change(screen.getByLabelText('Monitoring start date'), { target: { value: '2026-11-01' } })
    await waitFor(() => expect(metricsRequest).toHaveBeenLastCalledWith({
      commodity: 'onion', horizon_days: '7', start_date: '2026-11-01',
    }, expect.any(AbortSignal)))
    expect(summaryRequest).toHaveBeenLastCalledWith(expect.objectContaining({ commodity: 'onion', horizon_days: '7' }), expect.any(AbortSignal))
  })
})
