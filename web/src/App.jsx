import { useEffect, useRef, useState } from 'react'
import { checkSite, createJob, getHealth, getJob } from './api.js'
import MapView from './components/MapView.jsx'
import Progress from './components/Progress.jsx'
import Categories from './components/Categories.jsx'
import Sheet from './components/Sheet.jsx'

const DEFAULT_SIZE = { min: 200, max: 2000, default: 1000 }

// "33.68956, 72.81538" or "33.68956 72.81538" (as copied from Google Maps)
function parseCoords(text) {
  const nums = text.match(/-?\d+(\.\d+)?/g)
  if (!nums || nums.length !== 2) return null
  const [lat, lon] = nums.map(Number)
  if (Math.abs(lat) > 85 || Math.abs(lon) > 180) return null
  return { lat, lon }
}

const fmt = (v) => v.toFixed(5)

export default function App() {
  const [health, setHealth] = useState(null)
  const [serverError, setServerError] = useState(null)
  const [site, setSite] = useState(null)
  const [coordText, setCoordText] = useState('')
  const [coordError, setCoordError] = useState(null)
  const [size, setSize] = useState(DEFAULT_SIZE.default)
  const [place, setPlace] = useState('')
  const [check, setCheck] = useState(null)
  const [job, setJob] = useState(null)
  const [error, setError] = useState(null)
  const [view, setView] = useState('map') // map | sheet
  const [showCategories, setShowCategories] = useState(false)
  const [layers, setLayers] = useState({ satellite: true, categories: false, vectors: true })
  const poll = useRef(null)

  const limits = health?.size_m || DEFAULT_SIZE
  const result = job?.status === 'done' ? job.result : null
  const running = job && (job.status === 'queued' || job.status === 'running')

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setServerError('Cannot reach the server. Is the API running?'))
  }, [])

  // Is this a new site (one-time Google download) or already covered?
  useEffect(() => {
    setCheck(null)
    if (!site) return
    const t = setTimeout(() => {
      checkSite(site.lat, site.lon, size).then(setCheck).catch(() => {})
    }, 300)
    return () => clearTimeout(t)
  }, [site, size])

  useEffect(() => () => clearTimeout(poll.current), [])

  function pickSite(lat, lon) {
    if (running) return
    setSite({ lat, lon })
    setCoordText(`${fmt(lat)}, ${fmt(lon)}`)
    setCoordError(null)
  }

  function submitCoords(e) {
    e.preventDefault()
    const c = parseCoords(coordText)
    if (!c) {
      setCoordError('Type latitude, longitude, e.g. 33.68956, 72.81538')
      return
    }
    pickSite(c.lat, c.lon)
  }

  function follow(id) {
    getJob(id)
      .then((j) => {
        setJob(j)
        if (j.status === 'queued' || j.status === 'running') {
          poll.current = setTimeout(() => follow(id), 1000)
        } else if (j.status === 'error') {
          setError(j.error)
        }
      })
      .catch((e) => setError(e.message))
  }

  async function run() {
    setError(null)
    setShowCategories(false)
    setView('map')
    try {
      const j = await createJob({ lat: site.lat, lon: site.lon, size_m: size, place: place.trim() || null })
      setJob(j)
      if (j.status !== 'done') follow(j.id)
    } catch (e) {
      setError(e.message)
    }
  }

  function startOver() {
    clearTimeout(poll.current)
    setJob(null)
    setError(null)
    setShowCategories(false)
    setView('map')
  }

  const sizeOk = size >= limits.min && size <= limits.max

  return (
    <div className="app">
      <aside className="panel">
        <header>
          <h1>Site Map</h1>
          <p className="muted">Pick a place, get a site map of buildings, roads and land cover.</p>
        </header>

        {serverError && <div className="alert error">{serverError}</div>}

        <section className={running || result ? 'step done' : 'step'}>
          <h2><span>1</span> Location</h2>
          <form onSubmit={submitCoords} className="row">
            <input
              value={coordText}
              onChange={(e) => setCoordText(e.target.value)}
              placeholder="Latitude, longitude"
              disabled={running}
            />
            <button type="submit" className="secondary" disabled={running}>Go</button>
          </form>
          {coordError && <p className="hint error-text">{coordError}</p>}
          <p className="hint">…or click on the map to choose the site.</p>
        </section>

        <section className="step">
          <h2><span>2</span> Area</h2>
          <div className="row">
            <input
              type="range"
              min={limits.min}
              max={limits.max}
              step={50}
              value={size}
              onChange={(e) => setSize(Number(e.target.value))}
              disabled={running}
            />
            <input
              type="number"
              className="num"
              min={limits.min}
              max={limits.max}
              step={50}
              value={size}
              onChange={(e) => setSize(Number(e.target.value))}
              disabled={running}
            />
            <span className="unit">m</span>
          </div>
          <p className="hint">
            {size} × {size} m = {((size * size) / 1e6).toFixed(2)} km²
            {!sizeOk && <span className="error-text"> (choose {limits.min}–{limits.max} m)</span>}
          </p>
          <input
            value={place}
            onChange={(e) => setPlace(e.target.value)}
            placeholder="Place name on the sheet (optional)"
            maxLength={80}
            disabled={running}
          />
        </section>

        {site && check && !job && (
          <div className={check.new_site ? 'alert info' : 'alert ok'}>
            {check.saved
              ? 'This site was made before: the map opens right away.'
              : check.new_site
                ? 'New site: we first get Google building data for accuracy. This takes a few minutes, only the first time for this region.'
                : 'Data for this area is ready: the map takes about 20 seconds.'}
          </div>
        )}

        {!running && (
          <button className="primary" disabled={!site || !sizeOk || !!serverError} onClick={run}>
            {result ? 'Make again' : 'Make site map'}
          </button>
        )}

        {job && job.status !== 'done' && (
          <Progress job={job} stages={health?.stages} />
        )}
        {error && <div className="alert error">{error}</div>}

        {result && (
          <section className="step">
            <h2><span>3</span> Result</h2>
            <p className="hint">
              {result.place} · {result.size_m} m · {result.summary.buildings.total} buildings
              {job.reused ? ' · saved result' : ` · made in ${result.seconds}s`}
            </p>
            {result.warnings.map((w) => (
              <div key={w} className="alert warn">{w}</div>
            ))}
            <div className="tabs">
              <button className={view === 'map' ? 'tab active' : 'tab'} onClick={() => setView('map')}>Map</button>
              <button className={view === 'sheet' ? 'tab active' : 'tab'} onClick={() => setView('sheet')}>Sheet</button>
            </div>
            <label className="check">
              <input type="checkbox" checked={showCategories} onChange={(e) => {
                setShowCategories(e.target.checked)
                if (e.target.checked) { setView('map'); setLayers((l) => ({ ...l, categories: true })) }
              }} />
              Show categories
            </label>
            {showCategories && (
              <Categories summary={result.summary} styles={health?.styles} layers={layers} setLayers={setLayers} />
            )}
            <button className="link" onClick={startOver}>Pick another site</button>
          </section>
        )}
      </aside>

      <main className="stage">
        {view === 'sheet' && result ? (
          <Sheet result={result} />
        ) : (
          <MapView
            site={site}
            size={size}
            onPick={pickSite}
            result={result}
            layers={layers}
            styles={health?.styles}
            locked={running}
          />
        )}
      </main>
    </div>
  )
}
