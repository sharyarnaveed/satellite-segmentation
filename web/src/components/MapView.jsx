import { useEffect, useState } from 'react'
import {
  CircleMarker, GeoJSON, ImageOverlay, LayersControl, MapContainer, Rectangle, TileLayer, useMap, useMapEvents,
} from 'react-leaflet'
import { fileUrl, getGeoJSON } from '../api.js'

const ISLAMABAD = [33.69, 73.03]

// Square of side size_m around the site (same box the backend uses, close enough for display)
function siteBox({ lat, lon }, size) {
  const dLat = size / 2 / 111320
  const dLon = size / 2 / (111320 * Math.cos((lat * Math.PI) / 180))
  return [[lat - dLat, lon - dLon], [lat + dLat, lon + dLon]]
}

function ClickToPick({ onPick, locked }) {
  useMapEvents({
    click(e) {
      if (!locked) onPick(e.latlng.lat, e.latlng.lng)
    },
  })
  return null
}

function FlyTo({ site, size, result }) {
  const map = useMap()
  useEffect(() => {
    if (result) map.fitBounds(result.bounds, { padding: [20, 20] })
  }, [result, map])
  useEffect(() => {
    if (!site || result) return
    const box = siteBox(site, size)
    if (!map.getBounds().contains(box)) map.fitBounds(box, { padding: [60, 60], maxZoom: 16 })
  }, [site, map]) // eslint-disable-line react-hooks/exhaustive-deps
  return null
}

function featureStyle(styles) {
  return (f) => {
    const p = f.properties
    if (p.layer === 'road') {
      const r = styles?.roads?.[p.type]
      return { color: r?.color || '#1d2f6f', weight: p.type === 'main' ? 4 : p.type === 'footpath' ? 1 : 2, opacity: 0.95 }
    }
    if (p.layer === 'building') {
      return {
        color: styles?.building_edge || '#6b5a48', weight: 0.6,
        fillColor: styles?.use?.[p.use] || '#f6d7a7', fillOpacity: 0.9,
      }
    }
    if (p.layer === 'vacant') return { stroke: false, fillColor: styles?.use?.['Vacant plot'] || '#efe8d6', fillOpacity: 0.5 }
    return { stroke: false, fillColor: styles?.landcover?.[p.type] || '#c5ddb5', fillOpacity: 0.6 }
  }
}

function popup(f, layer) {
  const p = f.properties
  const lines = []
  if (p.layer === 'building') {
    lines.push(`<b>Building</b> · ${p.use}`, `${Math.round(p.area_m2)} m²`, `from ${p.source === 'google' ? 'Google' : 'our model'}`)
  } else if (p.layer === 'road') {
    lines.push(`<b>${p.name || 'Road'}</b>`, `${p.type} · ${Math.round(p.length_m)} m · ${p.width_m} m wide`)
  } else {
    lines.push(`<b>${p.type}</b>`, `${Math.round(p.area_m2)} m²`)
  }
  if (p.name && p.layer === 'building') lines.splice(1, 0, p.name)
  layer.bindPopup(lines.join('<br>'))
}

export default function MapView({ site, size, onPick, result, layers, styles, locked }) {
  const [vectors, setVectors] = useState(null)

  useEffect(() => {
    setVectors(null)
    if (!result) return
    getGeoJSON(result.name, 'site_map.geojson').then(setVectors).catch(() => setVectors(null))
  }, [result])

  return (
    <MapContainer center={ISLAMABAD} zoom={12} className="map" maxZoom={20}>
      <LayersControl position="topright">
        <LayersControl.BaseLayer checked name="Satellite">
          <TileLayer
            url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
            attribution="Imagery © Esri"
            maxNativeZoom={19}
            maxZoom={20}
          />
        </LayersControl.BaseLayer>
        <LayersControl.BaseLayer name="Streets">
          <TileLayer
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution="© OpenStreetMap contributors"
            maxNativeZoom={19}
            maxZoom={20}
          />
        </LayersControl.BaseLayer>
      </LayersControl>

      <ClickToPick onPick={onPick} locked={locked || !!result} />
      <FlyTo site={site} size={size} result={result} />

      {site && !result && (
        <>
          <Rectangle bounds={siteBox(site, size)} pathOptions={{ color: '#ff9800', weight: 2, dashArray: '6 4', fillOpacity: 0.08 }} />
          <CircleMarker center={[site.lat, site.lon]} radius={6} pathOptions={{ color: '#fff', weight: 2, fillColor: '#ff5722', fillOpacity: 1 }} />
        </>
      )}

      {result && layers.satellite && (
        <ImageOverlay url={fileUrl(result.name, 'site_image.png')} bounds={result.bounds} />
      )}
      {result && layers.categories && (
        <ImageOverlay url={fileUrl(result.name, 'site_categories.png')} bounds={result.bounds} opacity={0.8} />
      )}
      {result && layers.vectors && vectors && (
        <GeoJSON key={result.name} data={vectors} style={featureStyle(styles)} onEachFeature={popup} />
      )}
      {result && (
        <Rectangle bounds={result.bounds} pathOptions={{ color: '#ff9800', weight: 2, fill: false }} />
      )}
    </MapContainer>
  )
}
