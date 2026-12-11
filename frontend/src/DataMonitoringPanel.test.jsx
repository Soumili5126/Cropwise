// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'

vi.mock('./api.js', () => ({
  getApiError: (error) => ({ message: error.message }),
  getDataMonitoringSummary: vi.fn(),
  getMarketFreshness: vi.fn(),
  getModelReadiness: vi.fn(),
}))

import { getDataMonitoringSummary, getMarketFreshness, getModelReadiness } from './api.js'
import DataMonitoringPanel from './DataMonitoringPanel.jsx'

describe('data monitoring panel', () => {
  beforeEach(() => {
    vi.clearAllMocks()
  })

  it('shows loading state then refresh totals and exact market freshness rows', async () => {
    getDataMonitoringSummary.mockResolvedValue({
      as_of_date: '2026-11-26', freshness_threshold_days: 30, insufficient_history_observations: 30,
      latest_refresh: {
        status: 'partial_success', api_collection_status: 'partial_success', records_fetched: 7, records_added: 2,
        feature_generation: { status: 'success', crops_generated: 2 },
        training_dataset_preparation: { status: 'success', csvs_regenerated: 6, target_rows_added: 11, validation_failures: 0 },
      },
      refresh_counts: { failure: 1 },
      crops: { potato: { latest_observation_date: '2026-11-25', fresh_series: 1, stale_series: 1, missing_series: 0 } },
      warnings: [],
    })
    getMarketFreshness.mockResolvedValue({ series: [{
      Crop: 'potato', Commodity: 'Potato', Market: 'Market A APMC', Variety: 'Jyoti',
      Total_Observations: 40, Latest_Observation_Date: '2026-11-25', Days_Since_Latest: 1,
      Observations_Last_30_Days: 8, Freshness_Status: 'fresh', History_Status: 'sufficient_history', Data_Status: 'fresh',
    }] })
    getModelReadiness.mockResolvedValue({
      as_of_date: '2026-11-27',
      summary: {
        fresh_series: 1, stale_series: 0, eligible_for_experimental_evaluation: 1,
        already_in_production_registry: 0, not_yet_eligible: 0,
      },
      series: [{
        Crop: 'potato', Commodity: 'Potato', Market: 'Market A APMC', Variety: 'Jyoti',
        Horizon_Days: 1, Freshness_Status: 'fresh', Train_Rows: 80, Validation_Rows: 35,
        Test_Rows: 35, Readiness_Status: 'Eligible for experimental evaluation',
      }],
    })
    render(<DataMonitoringPanel />)
    expect(screen.getByRole('status').textContent).toContain('Loading data refresh status')
    expect(await screen.findByText('Refresh & data freshness')).toBeTruthy()
    expect(screen.getAllByText('partial_success')).toHaveLength(2)
    expect(screen.getByText('Training preparation')).toBeTruthy()
    expect(screen.getByText('6 CSVs · 11 new targets · 0 validation failures')).toBeTruthy()
    expect(screen.getAllByText('Market A APMC')).toHaveLength(2)
    expect(screen.getAllByText('fresh')).toHaveLength(2)
    expect(await screen.findByText('Model readiness by exact series')).toBeTruthy()
    expect(screen.getByText('Eligible for experimental evaluation')).toBeTruthy()
    expect(screen.getByText('80')).toBeTruthy()
  })

  it('shows a friendly error state', async () => {
    getDataMonitoringSummary.mockRejectedValue(new Error('Unavailable'))
    getMarketFreshness.mockRejectedValue(new Error('Unavailable'))
    getModelReadiness.mockRejectedValue(new Error('Unavailable'))
    render(<DataMonitoringPanel />)
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Couldn’t load data monitoring'))
  })
})
