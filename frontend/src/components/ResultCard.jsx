import ProbabilityBar from './ProbabilityBar.jsx'

export default function ResultCard({ result }) {
  const { fake, model } = result
  const unsure = fake > 0.4 && fake < 0.6
  const title = unsure ? 'Not sure' : fake >= 0.5 ? 'Likely AI-generated' : 'Likely a real photo'
  const tone = unsure ? '' : fake >= 0.5 ? 'fake' : 'real'
  return (
    <section className="card" aria-live="polite">
      <h2 className={tone}>{title}</h2>
      <ProbabilityBar fake={fake} />
      {unsure && <p>The model can’t tell clearly. Try a larger, less compressed copy.</p>}
      {model && <p className="muted">Model: {model}</p>}
    </section>
  )
}
