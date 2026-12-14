const links = [['detector', 'Detector'], ['results', 'Model results'], ['about', 'About']]

export default function Navbar({ page }) {
  return (
    <header className="nav">
      <div className="wrap nav-in">
        <a className="brand" href="#detector"><span className="mark" />TrueFrame</a>
        <nav>
          {links.map(([id, text]) => (
            <a key={id} href={`#${id}`} aria-current={page === id ? 'page' : undefined}>{text}</a>
          ))}
        </nav>
      </div>
    </header>
  )
}
