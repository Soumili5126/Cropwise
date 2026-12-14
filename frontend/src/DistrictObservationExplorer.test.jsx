// @vitest-environment jsdom
import React from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'

const { getResearchObservations } = vi.hoisted(() => ({ getResearchObservations: vi.fn() }))
vi.mock('./api.js', () => ({
  getResearchObservations,
  getResearchApiError: (error) => ({ message: error?.message || 'Request failed' }),
}))

import DistrictObservationExplorer from './DistrictObservationExplorer.jsx'

const districts = [
  { district: 'Nadia', crop: 'Onion', available: true },
  { district: 'Hooghly', crop: 'Onion', available: true },
  { district: 'Purba Bardhaman', crop: 'Onion', available: true },
]
const catalogResponse = { districts, district: null, selected_filters: null,
  options: { commodities: [], markets: [], varieties: [] }, source_metadata: null, summary: null,
  pagination: { page: 1, page_size: 50, total_records: 0, total_pages: 0 }, observations: [],
  chart: { available: false, reason: 'Select a district.', metric: 'Modal price', price_unit: 'INR/quintal', records: [] } }
const districtResponse = {
  ...catalogResponse,
  district: 'Nadia',
  options: { commodities: ['Onion'], markets: ['Nadia', 'Nadia APMC'], varieties: ['Other', 'Nasik'] },
  source_metadata: { source: 'Data.gov.in / AGMARKNET', retrieved_at: '2026-12-09T12:35:20Z', price_unit: 'INR/quintal' },
  summary: { total_source_records: 41, unique_observations_after_exact_deduplication: 30, conflicting_observation_count: 1,
    market_count: 2, variety_count: 2, earliest_observation_date: '2025-01-01', latest_observation_date: '2025-01-31',
    average_modal_price: 1420, average_modal_price_observation_count: 24 },
  pagination: { page: 1, page_size: 50, total_records: 30, total_pages: 1 },
  observations: [
    { arrival_date: '18/01/2025', observation_date: '2025-01-18', district: 'Nadia', market: 'Nadia', commodity: 'Onion', variety: 'Other', grade: 'FAQ', min_price: '1200', max_price: '1400', modal_price: '1300', price_unit: 'INR/quintal', conflict_status: 'conflicted', conflict_variant_count: 2, series_qualification: 'historical_visualization_eligible' },
  ],
  chart: { available: false, reason: 'Choose one exact market and variety.', metric: 'Modal price', price_unit: 'INR/quintal', records: [] },
}

describe('DistrictObservationExplorer', () => {
  afterEach(() => cleanup())

  it('loads districts from the API and renders actual summary and conflict status', async () => {
    getResearchObservations.mockReset().mockImplementation((params = {}) => Promise.resolve(params.district ? districtResponse : catalogResponse))
    render(<DistrictObservationExplorer />)
    expect(await screen.findByRole('heading', { name: 'District observation explorer' })).toBeTruthy()
    expect(await screen.findByText('Conflict · 2 variants')).toBeTruthy()
    expect(screen.getByRole('option', { name: 'Purba Bardhaman · Onion' })).toBeTruthy()
    expect(screen.getByText('41')).toBeTruthy()
    expect(screen.getByText(/Exact-deduplicated records/)).toBeTruthy()
    expect(getResearchObservations).toHaveBeenCalledWith({}, expect.anything())
  })

  it('shows an accessible loading state while the district catalog is pending', () => {
    getResearchObservations.mockReset().mockReturnValue(new Promise(() => {}))
    render(<DistrictObservationExplorer />)
    expect(screen.getByRole('status').textContent).toContain('Loading district research data')
  })

  it('sends exact filter values and resets dependent filters when district changes', async () => {
    getResearchObservations.mockReset().mockImplementation((params = {}) => Promise.resolve({
      ...districtResponse,
      district: params.district || null,
      selected_filters: { market: params.market || null, variety: params.variety || null },
      options: { commodities: ['Onion'], markets: ['Nadia', 'Nadia APMC'], varieties: ['Other', 'Nasik'] },
    }))
    render(<DistrictObservationExplorer />)
    const marketSelect = await screen.findByLabelText('Explorer market')
    fireEvent.change(marketSelect, { target: { value: 'Nadia APMC' } })
    await waitFor(() => expect(getResearchObservations).toHaveBeenLastCalledWith(
      expect.objectContaining({ district: 'Nadia', market: 'Nadia APMC', page: 1, page_size: 50 }), expect.anything(),
    ))
    fireEvent.change(screen.getByLabelText('Explorer variety'), { target: { value: 'Nasik' } })
    await waitFor(() => expect(getResearchObservations).toHaveBeenLastCalledWith(
      expect.objectContaining({ district: 'Nadia', market: 'Nadia APMC', variety: 'Nasik' }), expect.anything(),
    ))
    fireEvent.change(screen.getByLabelText('Research district'), { target: { value: 'Hooghly' } })
    await waitFor(() => expect(getResearchObservations).toHaveBeenLastCalledWith(
      expect.objectContaining({ district: 'Hooghly' }), expect.anything(),
    ))
    expect(screen.getByLabelText('Explorer market').value).toBe('')
    expect(screen.getByLabelText('Explorer variety').value).toBe('')
  })

  it('shows loading, empty, and request error states', async () => {
    getResearchObservations.mockReset().mockImplementation((params = {}) => Promise.resolve(params.district
      ? { ...districtResponse, observations: [], summary: { ...districtResponse.summary, unique_observations_after_exact_deduplication: 0 }, pagination: { page: 1, page_size: 50, total_records: 0, total_pages: 0 } }
      : catalogResponse))
    render(<DistrictObservationExplorer />)
    expect(await screen.findByText('No observations match these filters.')).toBeTruthy()

    getResearchObservations.mockReset().mockRejectedValue(new Error('Research API unavailable'))
    cleanup()
    render(<DistrictObservationExplorer />)
    expect(await screen.findByRole('alert')).toBeTruthy()
    expect(screen.getByText('Research API unavailable')).toBeTruthy()
  })
})
