import { useEffect, useState } from 'react'
import Navbar from './components/Navbar.jsx'
import Footer from './components/Footer.jsx'
import DetectorPage from './pages/DetectorPage.jsx'
import ModelResultsPage from './pages/ModelResultsPage.jsx'
import AboutPage from './pages/AboutPage.jsx'

const pages = { detector: DetectorPage, results: ModelResultsPage, about: AboutPage }
const read = () => (pages[window.location.hash.slice(1)] ? window.location.hash.slice(1) : 'detector')

export default function App() {
  const [page, setPage] = useState(read)
  useEffect(() => {
    const onChange = () => setPage(read())
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])
  const Page = pages[page]
  return (
    <>
      <Navbar page={page} />
      <main className="wrap"><Page /></main>
      <Footer />
    </>
  )
}
