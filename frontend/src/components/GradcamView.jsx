export default function GradcamView({ src }) {
  if (!src) return null
  return (
    <section className="card">
      <h3>Where the model looked</h3>
      <img src={src} alt="Grad-CAM heatmap over your image" />
      <p className="muted">Warmer areas influenced the answer more. They don’t prove those areas were edited.</p>
    </section>
  )
}
