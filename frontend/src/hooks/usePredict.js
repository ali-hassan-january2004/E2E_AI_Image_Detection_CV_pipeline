import { useEffect, useRef, useState } from 'react'
import { predictImage } from '../services/api.js'
import { validateImage } from '../utils/validateImage.js'

export function usePredict() {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const job = useRef(0)

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview) }, [preview])

  const reset = () => {
    job.current += 1
    setFile(null); setPreview(''); setResult(null); setError(''); setLoading(false)
  }
  const choose = (f) => {
    if (!f) return
    reset()
    const problem = validateImage(f)
    if (problem) return setError(problem)
    setFile(f)
    setPreview(URL.createObjectURL(f))
  }
  const analyze = async () => {
    const id = ++job.current
    setLoading(true); setError(''); setResult(null)
    try {
      const r = await predictImage(file)
      if (id === job.current) setResult(r)
    } catch (e) {
      if (id === job.current) setError(e.message)
    } finally {
      if (id === job.current) setLoading(false)
    }
  }
  return { file, preview, result, error, loading, choose, analyze, reset }
}
