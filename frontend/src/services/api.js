import axios from 'axios'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') ||
  'http://127.0.0.1:8000'

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 600000,
  headers: {
    Accept: 'application/json',
  },
})

api.interceptors.response.use(
  (response) => response,
  (error) => {
    const detail = error.response?.data?.detail
    const message =
      (typeof detail === 'string' ? detail : detail?.message) ||
      error.response?.data?.message ||
      error.message ||
      'An unexpected network error occurred.'

    return Promise.reject({
      ...error,
      message,
      detail: typeof detail === 'object' ? detail : null,
      status: error.response?.status ?? null,
    })
  },
)

export { API_BASE_URL }
export default api
