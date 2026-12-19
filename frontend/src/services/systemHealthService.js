import api from './api'

/**
 * Fetch overall system, service, document integrity, and storage health
 * from GET /system/health.
 */
export async function getSystemHealth() {
  const { data } = await api.get('/system/health')
  return data
}
