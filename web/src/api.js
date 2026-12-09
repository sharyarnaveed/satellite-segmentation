// Small client for the FastAPI backend (api/main.py).

async function call(path, options) {
  const r = await fetch(path, options)
  const body = await r.json().catch(() => ({}))
  if (!r.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join(', ') : body.detail
    throw new Error(detail || `Server error ${r.status}`)
  }
  return body
}

export const getHealth = () => call('/api/health')

export const checkSite = (lat, lon, size_m) =>
  call(`/api/check?lat=${lat}&lon=${lon}&size_m=${size_m}`)

export const createJob = (params) =>
  call('/api/jobs', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  })

export const getJob = (id) => call(`/api/jobs/${id}`)

export const fileUrl = (site, file) => `/api/sites/${site}/${file}`

export const getGeoJSON = (site, file) => call(fileUrl(site, file))
