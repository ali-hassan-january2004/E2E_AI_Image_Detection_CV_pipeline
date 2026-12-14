import MetricsTable from '../components/MetricsTable.jsx'
import rows from '../data/modelResults.json'

export default function ModelResultsPage() {
  return (
    <>
      <h1>Model results</h1>
      <p className="lead">How each model performs on test images, including generators it never saw in training.</p>
      <MetricsTable rows={rows} />
    </>
  )
}
