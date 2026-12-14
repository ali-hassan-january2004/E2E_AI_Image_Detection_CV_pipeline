const steps = [
  ['Upload', 'You choose an image from your device.'],
  ['Analyze', 'A neural network looks for patterns common in generated images.'],
  ['Explain', 'Grad-CAM highlights the areas that shaped the answer.'],
]

export default function AboutPage() {
  return (
    <>
      <h1>How TrueFrame works</h1>
      <ol className="steps">{steps.map(([t, d]) => <li key={t}><h3>{t}</h3><p>{d}</p></li>)}</ol>
      <h2>Limits</h2>
      <p className="lead">Results can be wrong for new AI generators, heavily compressed images, screenshots and edited photos.</p>
    </>
  )
}
