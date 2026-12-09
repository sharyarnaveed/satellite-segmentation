const ORDER = ['google', 'image', 'model', 'vectors', 'map']

const FALLBACK = {
  google: 'New site: getting Google building data for accuracy (first time only)',
  image: 'Downloading the satellite image',
  model: 'Running the model',
  vectors: 'Roads, buildings and names (OSM + Google)',
  map: 'Drawing the map',
}

export default function Progress({ job, stages }) {
  const labels = stages || FALLBACK
  const keys = ORDER.filter((k) => k !== 'google' || job.new_site)
  const pct = job.google_pct ?? 0

  function status(k) {
    if (job.status === 'done') return 'done'
    if (k === 'google') return pct >= 100 ? 'done' : job.status === 'running' ? 'active' : 'pending'
    if (job.done?.includes(k)) return 'done'
    if (job.stage === k) return 'active'
    return 'pending'
  }

  return (
    <div className="progress">
      {job.status === 'queued' && (
        <p className="hint">Waiting in line… position {job.queue_position ?? 1}</p>
      )}
      <ol>
        {keys.map((k) => {
          const st = status(k)
          return (
            <li key={k} className={st}>
              <span className="dot">{st === 'done' ? '✓' : ''}</span>
              <div className="label">
                {labels[k]}
                {k === 'image' && st === 'active' && job.image_tiles?.total > 0 && (
                  <>
                    <div className="bar">
                      <div style={{ width: `${(job.image_tiles.done / job.image_tiles.total) * 100}%` }} />
                    </div>
                    <small className="muted">
                      {job.image_tiles.done} / {job.image_tiles.total} tiles
                      {' · '}{Math.round((job.image_tiles.done / job.image_tiles.total) * 100)}%
                      {' · saved, so this place is fast next time'}
                    </small>
                  </>
                )}
                {k === 'google' && st !== 'done' && (
                  <>
                    <div className="bar"><div style={{ width: `${pct}%` }} /></div>
                    <small className="muted">
                      {pct.toFixed(0)}% · first time only, later sites in this region are fast
                      {job.stage === 'google' && job.done?.includes('model') && ' · map is ready, waiting for this'}
                    </small>
                  </>
                )}
              </div>
            </li>
          )
        })}
      </ol>
      {job.elapsed != null && <p className="hint">{Math.round(job.elapsed)} s</p>}
    </div>
  )
}
