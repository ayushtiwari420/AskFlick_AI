import api from './api'

/**
 * List all registered documents from GET /documents/
 * @returns {Promise<{ total_documents: number, documents: Array }>}
 */
export async function listDocuments() {
  const { data } = await api.get('/documents/')
  return data
}

/**
 * Upload a PDF document to POST /documents/upload.
 * Let the browser set the multipart/form-data boundary automatically.
 * @param {File} file
 */
export async function uploadDocument(file) {
  const formData = new FormData()
  formData.append('file', file)

  const { data } = await api.post('/documents/upload', formData)
  return data
}
