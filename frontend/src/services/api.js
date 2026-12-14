const BASE = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/$/, '')

// Expected reply: { "fake_probability": 0.93, "model": "ResNet18", "gradcam": "<base64 png>" }
export async function predictImage(file) {
  const body = new FormData()
  body.append('file', file)
  let res
  try {
    res = await fetch(`${BASE}/predict`, { method: 'POST', body, signal: AbortSignal.timeout(60000) })
  } catch {
    throw new Error('Could not reach the server. Check that the backend is running, then try again.')
  }
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : `The server returned error ${res.status}.`)
  const fake = data.fake_probability ?? data.probabilities?.fake
  if (typeof fake !== 'number') throw new Error('The server reply has no fake_probability value.')
  const g = data.gradcam
  return { fake, model: data.model, gradcam: g && (g.startsWith('data:') || g.startsWith('http') ? g : `data:image/png;base64,${g}`) }
}
