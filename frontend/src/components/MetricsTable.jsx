const cols = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1'], ['unseen', 'Unseen generators']]
const show = (v) => (typeof v === 'number' ? `${(v * 100).toFixed(1)}%` : 'Pending')

export default function MetricsTable({ rows }) {
  return (
    <div className="card scroll">
      <table>
        <thead><tr><th>Model</th>{cols.map(([k, t]) => <th key={k}>{t}</th>)}</tr></thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.name}><th>{r.name}</th>{cols.map(([k]) => <td key={k}>{show(r[k])}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
