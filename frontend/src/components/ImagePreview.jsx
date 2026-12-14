export default function ImagePreview({ src, name, onClear }) {
  return (
    <figure className="preview">
      <img src={src} alt={`Selected file ${name}`} />
      <figcaption><span>{name}</span><button className="btn ghost" onClick={onClear}>Remove</button></figcaption>
    </figure>
  )
}
