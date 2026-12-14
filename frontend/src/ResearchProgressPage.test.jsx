// @vitest-environment jsdom
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

const { getResearchObservations } = vi.hoisted(() => ({
  getResearchObservations: vi.fn(),
}))

vi.mock('./api.js', () => ({
  getResearchObservations,
  getResearchApiError: (error) => ({ message: error?.message || 'Request failed' }),
}))

import ResearchProgressPage from './ResearchProgressPage.jsx'

const observationSummary = {
  districts: [{ district: 'Nadia', crop: 'Onion', available: true }],
  district: 'Nadia',
  selected_filters: { district: 'Nadia', commodity: null, market: null, variety: null, start_date: null, end_date: null },
  options: { commodities: ['Onion'], markets: [], varieties: [] },
  source_metadata: { source: 'Approved Nadia research dataset', retrieved_at: '2026-12-09T00:00:00Z' },
  summary: {
    total_source_records: 20141, unique_observations_after_exact_deduplication: 15791,
    conflicting_observation_count: 86, market_count: 13, variety_count: 6,
    earliest_observation_date: '2008-02-05', latest_observation_date: '2026-12-08',
    average_modal_price: null, average_modal_price_observation_count: 0,
  },
  pagination: { page: 1, page_size: 50, total_records: 0, total_pages: 0 },
  observations: [],
  chart: { available: false, reason: 'Choose an exact market and variety.', metric: 'Modal price', price_unit: 'INR/quintal', records: [] },
}

describe('ResearchProgressPage', () => {
  afterEach(() => cleanup())

  it('shows only the district observation explorer and its approved observation data', async () => {
    getResearchObservations.mockReset().mockResolvedValue(observationSummary)

    render(<ResearchProgressPage />)

    expect(await screen.findByRole('heading', { name: 'District observation explorer' })).toBeTruthy()
    expect(screen.getByLabelText('Research district')).toBeTruthy()
    expect(screen.getByLabelText('Exact market')).toBeTruthy()
    expect(screen.getByLabelText('Exact variety')).toBeTruthy()
    expect(screen.getByText('20,141')).toBeTruthy()
    expect(screen.queryByText('Research readiness')).toBeNull()
    expect(screen.queryByText('Pilot progress')).toBeNull()
    expect(screen.queryByText('Nadia–Hooghly benchmark')).toBeNull()
  })
})
