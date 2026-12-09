import { useRef, useState } from 'react'
import { fileUrl } from '../api.js'

// The A4 site map sheet: preview (PNG), print (PDF) and downloads.
export default function Sheet({ result }) {
  const frame = useRef(null)
  const [printing, setPrinting] = useState(false)
  const pdf = fileUrl(result.name, 'site_map.pdf')

  function print() {
    setPrinting(true)
    const f = frame.current
    f.onload = () => {
      try {
        f.contentWindow.focus()
        f.contentWindow.print()
      } catch {
        window.open(pdf, '_blank') // browser blocks printing inside the frame: open the PDF instead
      }
      setPrinting(false)
    }
    f.src = `${pdf}?t=${Date.now()}`
  }

  return (
    <div className="sheet">
      <div className="sheet-bar">
        <button className="primary" onClick={print} disabled={printing}>
          {printing ? 'Opening print…' : 'Print sheet'}
        </button>
        <a className="button secondary" href={pdf} target="_blank" rel="noreferrer">Open PDF</a>
        <a className="button secondary" href={fileUrl(result.name, 'site_map.png')} download>PNG</a>
        <a className="button secondary" href={fileUrl(result.name, 'site_map.geojson')} download>GeoJSON</a>
      </div>
      <div className="sheet-paper">
        <img src={fileUrl(result.name, 'site_map.png')} alt={`Site map of ${result.place}`} />
      </div>
      <iframe ref={frame} title="print" className="print-frame" />
    </div>
  )
}
