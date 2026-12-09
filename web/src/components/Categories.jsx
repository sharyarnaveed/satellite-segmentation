const area = (m2) => (m2 >= 10000 ? `${(m2 / 10000).toFixed(2)} ha` : `${Math.round(m2).toLocaleString()} m²`)
const length = (m) => (m >= 1000 ? `${(m / 1000).toFixed(2)} km` : `${Math.round(m)} m`)

export default function Categories({ summary, styles, layers, setLayers }) {
  const toggle = (k) => setLayers((l) => ({ ...l, [k]: !l[k] }))
  const classes = [...summary.classes].sort((a, b) => b.area_m2 - a.area_m2)
  const uses = Object.entries(summary.buildings.by_use).sort((a, b) => b[1] - a[1])
  const roads = Object.entries(summary.roads_m).sort((a, b) => b[1] - a[1])

  return (
    <div className="categories">
      <div className="layer-toggles">
        <label className="check"><input type="checkbox" checked={layers.categories} onChange={() => toggle('categories')} /> Model categories</label>
        <label className="check"><input type="checkbox" checked={layers.vectors} onChange={() => toggle('vectors')} /> Buildings &amp; roads</label>
        <label className="check"><input type="checkbox" checked={layers.satellite} onChange={() => toggle('satellite')} /> Satellite image</label>
      </div>

      <h3>Land cover (model)</h3>
      <table>
        <tbody>
          {classes.map((c) => (
            <tr key={c.name}>
              <td><span className="swatch" style={{ background: c.color }} />{c.name}</td>
              <td className="bar-cell"><div className="mini-bar" style={{ width: `${c.share}%`, background: c.color }} /></td>
              <td className="r">{c.share}%</td>
              <td className="r muted">{area(c.area_m2)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      <h3>Buildings · {summary.buildings.total}</h3>
      <table>
        <tbody>
          {uses.map(([u, n]) => (
            <tr key={u}>
              <td><span className="swatch" style={{ background: styles?.use?.[u] || '#ccc' }} />{u}</td>
              <td className="r">{n}</td>
            </tr>
          ))}
          <tr className="muted">
            <td colSpan={2}>
              {summary.buildings.by_source.google || 0} from Google, {summary.buildings.by_source.model || 0} found by our model
            </td>
          </tr>
        </tbody>
      </table>

      <h3>Roads</h3>
      <table>
        <tbody>
          {roads.map(([t, m]) => (
            <tr key={t}>
              <td><span className="swatch line" style={{ background: styles?.roads?.[t]?.color || '#333' }} />{styles?.roads?.[t]?.label || t}</td>
              <td className="r">{length(m)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
