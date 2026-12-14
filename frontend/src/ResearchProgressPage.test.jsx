// @vitest-environment jsdom
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

const { getResearchProgress, getResearchReadiness, getResearchObservations } = vi.hoisted(() => ({
  getResearchProgress: vi.fn(), getResearchReadiness: vi.fn(),
  getResearchObservations: vi.fn(() => Promise.resolve({ districts: [], district: null, selected_filters: null,
    options: { commodities: [], markets: [], varieties: [] }, source_metadata: null, summary: null,
    pagination: { page: 1, page_size: 50, total_records: 0, total_pages: 0 }, observations: [],
    chart: { available: false, reason: null, metric: 'Modal price', price_unit: 'INR/quintal', records: [] } })),
}))
vi.mock('./api.js', () => ({
  getResearchProgress,
  getResearchReadiness,
  getResearchObservations,
  getApiError: (error) => ({ message: error?.message || 'Request failed' }),
}))

import ResearchProgressPage from './ResearchProgressPage.jsx'

const summary = {
  refreshed_at: '2026-12-14T10:00:00Z', refresh_interval_seconds: 300,
  pilots: [
    {
      district: 'Nadia', crop: 'Onion', status: 'Research and comparative experiments complete', available: true,
      source_retrieval_date: '2026-12-09', unique_observation_count: 15791, exact_market_count: 13, exact_variety_count: 6,
      historical_visualization: { eligible_count: 24, reviewed_count: 28 },
      one_day_research: { eligible_count: 9, reviewed_count: 28 }, seven_day_research: { eligible_count: 9, reviewed_count: 28 },
      latest_observation_date: '2026-12-08', freshness_status: 'fresh', days_since_latest_observation: 6,
      quality_warnings: ['86 conflicting observation keys were excluded from qualification.'], last_updated_at: '2026-12-11T10:00:00Z',
    },
    {
      district: 'Hooghly', crop: 'Onion', status: 'Rolling-origin research complete', available: true,
      source_retrieval_date: '2026-12-11', unique_observation_count: 11100, exact_market_count: 11, exact_variety_count: 8,
      historical_visualization: { eligible_count: 15, reviewed_count: 23 },
      one_day_research: { eligible_count: 10, reviewed_count: 23 }, seven_day_research: { eligible_count: 10, reviewed_count: 23 },
      latest_observation_date: '2026-12-10', freshness_status: 'stale', days_since_latest_observation: 40,
      quality_warnings: ['6 conflicting observation keys were excluded from qualification.'], last_updated_at: '2026-12-11T10:00:00Z',
    },
    {
      district: 'Purba Bardhaman', crop: 'Onion', status: 'Data qualification complete; forecasting experiment not run', available: true,
      source_retrieval_date: '2026-12-11', unique_observation_count: 14146, exact_market_count: 6, exact_variety_count: 4,
      historical_visualization: { eligible_count: 11, reviewed_count: 13 },
      one_day_research: { eligible_count: 4, reviewed_count: 13 }, seven_day_research: { eligible_count: 4, reviewed_count: 13 },
      latest_observation_date: '2026-12-10', freshness_status: 'fresh', days_since_latest_observation: 4,
      quality_warnings: ['No one-day eligible series met the per-series freshness screen.'], last_updated_at: '2026-12-11T10:00:00Z',
    },
  ],
  benchmark: {
    status: 'completed', analysis_date: '2026-12-11', window_count: 6, evaluated_series_windows: 36,
    selected_series_per_horizon: { Nadia: { '1': 1, '7': 1 }, Hooghly: { '1': 2, '7': 2 } },
    persistence_mae_win_rates: [{ district: 'Nadia', horizon_days: 1, wins: 6, series_windows: 6, win_rate: 1 }],
    production_integration: false, limitations: ['Research only.'],
  },
  milestones: [{ id: 'acquisition', label: 'Nadia–Onion data acquisition', date: '2026-12-09', status: 'complete' }],
}

describe('ResearchProgressPage', () => {
  afterEach(() => cleanup())

  it('shows readiness dimensions and exact series assessments separately from production status', async () => {
    getResearchProgress.mockReset().mockResolvedValue(summary)
    getResearchReadiness.mockReset().mockResolvedValue({
      assessed_at: '2026-12-14T10:00:00Z', classification_criteria: ['Eligibility is not production readiness.'],
      districts: [{ district: 'Hooghly', crop: 'Onion', assessment_status: 'experiment_completed',
        dimensions: { current_freshness: { status: 'requires_more_evidence', limitations: ['Stale.'] } },
        series: [{ market: 'Champadanga APMC', variety: 'Nasik', data_freshness: 'stale', data_quality: 'acceptable_with_flags',
          forecasting_research_eligibility: { '1': 'eligible', '7': 'eligible' },
          out_of_sample_evaluation: { status: 'experiment_completed' }, performance_stability: { status: 'requires_more_evidence' },
          evaluation_metrics: [], limitations: ['Per-series metrics unavailable.'] }],
        evidence_references: ['approved-summary.json'], limitations: ['Research only.'] }],
    })
    render(<ResearchProgressPage />)
    expect(await screen.findByRole('heading', { name: 'Research readiness' })).toBeTruthy()
    expect(screen.getByText('Champadanga APMC / Nasik')).toBeTruthy()
    expect(screen.getAllByText(/production readiness/).length).toBeGreaterThan(0)
  })

  it('renders pilot cards, series eligibility, freshness warnings, and the benchmark caveat', async () => {
    getResearchProgress.mockReset().mockResolvedValue(summary)
    getResearchReadiness.mockReset().mockResolvedValue({ assessed_at: '2026-12-14T10:00:00Z', classification_criteria: [], districts: [] })
    render(<ResearchProgressPage />)
    expect(await screen.findByRole('heading', { name: 'Nadia' })).toBeTruthy()
    expect(screen.getByText('15,791')).toBeTruthy()
    expect(screen.getByText('24')).toBeTruthy()
    expect(screen.getAllByText('Historical visualization')).toHaveLength(3)
    expect(screen.getByRole('alert').textContent).toContain('40 days old')
    expect(screen.getByText(/No one-day eligible series met/)).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'Nadia–Hooghly benchmark' })).toBeTruthy()
    expect(screen.getByText(/do not indicate production model availability/)).toBeTruthy()
  })

  it('shows the initial loading state', () => {
    getResearchProgress.mockReset().mockReturnValue(new Promise(() => {}))
    getResearchReadiness.mockReset().mockReturnValue(new Promise(() => {}))
    render(<ResearchProgressPage />)
    expect(screen.getByRole('status').textContent).toContain('Loading approved research summaries')
  })

  it('shows request errors and retries through the manual action', async () => {
    getResearchProgress.mockReset().mockRejectedValueOnce(new Error('Research API unavailable')).mockResolvedValueOnce(summary)
    getResearchReadiness.mockReset().mockResolvedValue({ assessed_at: '2026-12-14T10:00:00Z', classification_criteria: [], districts: [] })
    render(<ResearchProgressPage />)
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(screen.getByText('Research API unavailable')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByRole('heading', { name: 'Purba Bardhaman' })).toBeTruthy()
    expect(getResearchProgress).toHaveBeenCalledTimes(2)
  })

  it('represents a missing research artifact without inventing values', async () => {
    getResearchProgress.mockReset().mockResolvedValue({
      ...summary,
      pilots: [{ ...summary.pilots[0], available: false, status: 'Research summary unavailable', unique_observation_count: null,
        exact_market_count: null, exact_variety_count: null, historical_visualization: null, one_day_research: null,
        seven_day_research: null, latest_observation_date: null, source_retrieval_date: null, freshness_status: 'unknown',
        days_since_latest_observation: null, quality_warnings: ['An approved research summary is unavailable or invalid.'] }],
      benchmark: null,
    })
    getResearchReadiness.mockReset().mockResolvedValue({ assessed_at: '2026-12-14T10:00:00Z', classification_criteria: [], districts: [] })
    render(<ResearchProgressPage />)
    expect(await screen.findByText('Summary unavailable')).toBeTruthy()
    expect(screen.getByText('An approved research summary is unavailable or invalid.')).toBeTruthy()
    expect(screen.getByText('Benchmark summary is unavailable. No performance claims are shown.')).toBeTruthy()
  })
})
