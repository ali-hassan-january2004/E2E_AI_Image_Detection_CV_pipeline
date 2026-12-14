import UploadBox from '../components/UploadBox.jsx'
import ImagePreview from '../components/ImagePreview.jsx'
import Loader from '../components/Loader.jsx'
import ErrorMessage from '../components/ErrorMessage.jsx'
import ResultCard from '../components/ResultCard.jsx'
import GradcamView from '../components/GradcamView.jsx'
import { usePredict } from '../hooks/usePredict.js'

export default function DetectorPage() {
  const { file, preview, result, error, loading, choose, analyze, reset } = usePredict()
  return (
    <>
      <h1>Is this photo real, or made by AI?</h1>
      <p className="lead">Upload an image and get an estimate in seconds, with a heatmap of what the model noticed.</p>
      <div className="grid">
        <div>
          {file ? <ImagePreview src={preview} name={file.name} onClear={reset} /> : <UploadBox onFile={choose} />}
          {file && <button className="btn" onClick={analyze} disabled={loading}>Check image</button>}
          <ErrorMessage message={error} />
        </div>
        <div>
          {loading && <Loader />}
          {result && <><ResultCard result={result} /><GradcamView src={result.gradcam} /></>}
          {!loading && !result && <p className="card muted">Your result will appear here.</p>}
        </div>
      </div>
    </>
  )
}
