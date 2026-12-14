import { useState } from 'react'

export default function UploadBox({ onFile }) {
  const [over, setOver] = useState(false)
  const drop = (e) => {
    e.preventDefault()
    setOver(false)
    onFile(e.dataTransfer.files[0])
  }
  return (
    <label className={`upload ${over ? 'over' : ''}`} onDragOver={(e) => { e.preventDefault(); setOver(true) }}
      onDragLeave={() => setOver(false)} onDrop={drop}>
      <input type="file" accept="image/jpeg,image/png,image/webp" className="sr"
        onChange={(e) => { onFile(e.target.files[0]); e.target.value = '' }} />
      <strong>Drop an image here</strong>
      <span>or click to choose one (JPG, PNG or WEBP, up to 5 MB)</span>
    </label>
  )
}
