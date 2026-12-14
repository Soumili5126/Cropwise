import axios from 'axios'

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL || '/api'

export const api = axios.create({
  baseURL: configuredBaseUrl.replace(/\/+$/, ''),
  timeout: 15000,
  headers: { Accept: 'application/json' },
})

function getData(response) {
  const body = response.data
  if (!body?.success || !body?.data) {
    throw new Error('The backend returned an unexpected response.')
  }
  return body.data
}

export async function getHealth(signal) {
  return getData(await api.get('/health/', { signal }))
}

export async function getCommodities(signal) {
  const data = getData(await api.get('/commodities/', { signal }))
  return data.commodities
}

export async function getMarkets(commodity, signal) {
  const data = getData(await api.get('/markets/', { params: { commodity }, signal }))
  return data.markets
}

export async function getVarieties(commodity, market, signal) {
  const data = getData(await api.get('/varieties/', { params: { commodity, market }, signal }))
  return data.varieties
}

export async function predictPrice(request) {
  return getData(await api.post('/predictions/', request))
}

export async function getPriceHistory(request, signal) {
  return getData(await api.get('/prices/history/', { params: request, signal }))
}

export async function getMonitoringSummary(request = {}, signal) {
  return getData(await api.get('/monitoring/summary/', { params: request, signal }))
}

export async function getMonitoringMetrics(request = {}, signal) {
  return getData(await api.get('/monitoring/metrics/', { params: request, signal }))
}

export async function getDataMonitoringSummary(signal) {
  return getData(await api.get('/data-monitoring/summary/', { signal }))
}

export async function getDataRefreshHistory(limit = 20, signal) {
  return getData(await api.get('/data-monitoring/refresh-history/', { params: { limit }, signal }))
}

export async function getMarketFreshness(request = {}, signal) {
  return getData(await api.get('/data-monitoring/market-freshness/', { params: request, signal }))
}

export async function getModelReadiness(signal) {
  return getData(await api.get('/data-monitoring/model-readiness/', { signal }))
}

export async function getResearchProgress(signal) {
  return getData(await api.get('/research/progress/', { signal }))
}

export async function getResearchReadiness(signal) {
  return getData(await api.get('/research/readiness/', { signal }))
}

export async function getResearchObservations(request = {}, signal) {
  return getData(await api.get('/research/observations/', { params: request, signal }))
}

export function getApiError(error) {
  const payload = error?.response?.data?.error
  if (payload) {
    if (payload.code === 'no_historical_observations') {
      return {
        code: payload.code,
        message: 'A reliable forecast is currently unavailable for this selected market and variety. No other market or model was substituted.',
        details: [],
      }
    }
    if (Number(error?.response?.status) >= 500) {
      return {
        code: payload.code || 'server_error',
        message: 'The forecast service could not complete this request. Please try again later.',
        details: [],
      }
    }
    const fieldErrors = Object.values(payload.details || {}).flat()
    return {
      code: payload.code || 'request_error',
      message: payload.message || fieldErrors[0] || 'The request could not be completed.',
      details: fieldErrors,
    }
  }
  if (error?.code === 'ERR_CANCELED') return null
  if (error?.code === 'ECONNABORTED') {
    return { code: 'timeout', message: 'The backend took too long to respond. Please try again.' }
  }
  if (error?.request) {
    return {
      code: 'backend_unavailable',
      message: 'The prediction backend could not be reached. Check that Django is running and the API URL is correct.',
    }
  }
  return { code: 'request_error', message: error?.message || 'Something went wrong. Please try again.' }
}

export function getResearchApiError(error) {
  if (error?.code === 'ERR_CANCELED') return null
  if (Number(error?.response?.status) >= 500) {
    return { code: error.response.data?.error?.code || 'research_service_unavailable', message: 'Approved research observations are temporarily unavailable. Please try again.' }
  }
  return getApiError(error)
}
