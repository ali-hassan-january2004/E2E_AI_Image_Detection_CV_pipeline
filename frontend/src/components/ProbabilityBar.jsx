export default function ProbabilityBar({ fake }) {
  const ai = Math.round(fake * 100)
  return (
    <div>
      <div className="scale" role="img" aria-label={`${ai}% AI, ${100 - ai}% real`}>
        <div style={{ width: `${100 - ai}%` }} />
      </div>
      <div className="ends"><span>Real {100 - ai}%</span><span>AI-generated {ai}%</span></div>
    </div>
  )
}
