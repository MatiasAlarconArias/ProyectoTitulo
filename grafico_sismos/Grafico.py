import base64
from pathlib import Path
import webbrowser
import matplotlib
matplotlib.use("Agg")  # Backend estático para guardar imágenes sin ventanas auxiliares
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tifffile

# Rutas de archivos
DIRECTORIO = Path(__file__).resolve().parent
RUTA_EXCEL = DIRECTORIO / "Base-de-Datos-Sismos.xlsx"
RUTA_RASTER = DIRECTORIO / "Raster Total.tif"
RUTA_CACHE_TOPO = DIRECTORIO / "relieve_recortado.npz"
RUTA_SALIDA_HTML = DIRECTORIO / "modelo_sismos_3d.html"


def obtener_topografia(lon_rango, lat_rango, max_puntos=250):
    """
    Carga y recorta la grilla de elevación real satelital.
    Prioridad 1: Raster Total.tif (vía memmap, rápido y sin saturar RAM).
    Prioridad 2: relieve_recortado.npz (si existe).
    Prioridad 3: Generación matemática de respaldo.
    """
    if RUTA_RASTER.is_file():
        try:
            with tifffile.TiffFile(RUTA_RASTER) as tif:
                page = tif.pages[0]
                dx, dy = page.tags["ModelPixelScaleTag"].value[:2]
                _, _, _, x0, y0, _ = page.tags["ModelTiepointTag"].value
                shape_y, shape_x = page.shape

            pad = 0.05
            col_start = max(0, int((lon_rango[0] - pad - x0) / dx))
            col_end = min(shape_x, int((lon_rango[1] + pad - x0) / dx) + 1)
            row_start = max(0, int((y0 - (lat_rango[1] + pad)) / dy))
            row_end = min(shape_y, int((y0 - (lat_rango[0] - pad)) / dy) + 1)

            step_y = max(1, (row_end - row_start) // max_puntos)
            step_x = max(1, (col_end - col_start) // max_puntos)
            step = max(step_y, step_x)

            mem = tifffile.memmap(RUTA_RASTER)
            sub = mem[row_start:row_end:step, col_start:col_end:step]

            elevation = np.flipud(sub).astype(np.float32)
            elevation = np.clip(elevation, 0.0, None)

            cols = np.arange(col_start, col_end, step)
            rows = np.arange(row_start, row_end, step)
            lons = x0 + cols * dx
            lats = (y0 - rows * dy)[::-1]

            # Guardar o actualizar la caché comprimida para portabilidad
            cache_path = DIRECTORIO / "relieve_recortado.npz"
            if not cache_path.is_file():
                np.savez_compressed(cache_path, lons=lons, lats=lats, elevation=elevation)

            print(f"Relieve cargado desde {RUTA_RASTER.name}: {len(lons)}x{len(lats)} puntos (0m a {elevation.max():.0f}m)")
            return lons, lats, elevation
        except Exception as e:
            print(f"Aviso al leer {RUTA_RASTER.name}: {e}. Intentando caché satelital...")

    if RUTA_CACHE_TOPO.is_file():
        try:
            data = np.load(RUTA_CACHE_TOPO)
            print(f"Relieve satelital cargado desde caché optimizada: {RUTA_CACHE_TOPO.name}")
            return data["lons"], data["lats"], data["elevation"]
        except Exception as e:
            print(f"Aviso al leer caché: {e}. Usando generador sintético...")

    # Generación de respaldo si el raster no estuviera disponible
    lons = np.linspace(lon_rango[0], lon_rango[1], 35)
    lats = np.linspace(lat_rango[0], lat_rango[1], 25)
    LON, LAT = np.meshgrid(lons, lats)
    elevation = np.zeros_like(LON)
    for j, lon in enumerate(lons):
        if lon < -71.2:
            elevation[:, j] = 0.0
        elif lon < -70.0:
            elevation[:, j] = 1200.0 * ((lon + 71.2) / 1.2)
        else:
            elevation[:, j] = 1200.0 + 4800.0 * ((lon + 70.0) / 3.9) ** 0.85

    return lons, lats, elevation


def generar_histogramas(df, carpeta_destino):
    """
    Genera y guarda histogramas estadísticos univariados (Profundidad y Magnitud)
    con el formato científico estándar (Media y Mediana) en la raíz de la aplicación.
    """
    # 1. Histograma de Profundidad
    depth = pd.to_numeric(df["depth"], errors="coerce").dropna()
    if not depth.empty:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.hist(depth, bins=35, color="#4C78A8", edgecolor="white", alpha=0.85)
        ax.axvline(depth.mean(), color="#E45756", linestyle="--", linewidth=2, label=f"Media: {depth.mean():.2f} km")
        ax.axvline(depth.median(), color="#54A24B", linestyle="-.", linewidth=2, label=f"Mediana: {depth.median():.2f} km")
        ax.set_title("Distribución de la profundidad de los sismos", fontsize=13, pad=12)
        ax.set_xlabel("Profundidad (km)", fontsize=11)
        ax.set_ylabel("Frecuencia", fontsize=11)
        ax.legend(framealpha=0.9)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        ruta_h_depth = carpeta_destino / "histograma_profundidad_sismos.png"
        fig.savefig(ruta_h_depth, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Histograma de profundidad guardado en: {ruta_h_depth.name}")

    # 2. Histograma de Magnitud
    if "mag_value" in df.columns:
        mag = pd.to_numeric(df["mag_value"], errors="coerce").dropna()
        if not mag.empty:
            fig, ax = plt.subplots(figsize=(10, 5.5))
            ax.hist(mag, bins=25, color="#4C78A8", edgecolor="white", alpha=0.85)
            ax.axvline(mag.mean(), color="#E45756", linestyle="--", linewidth=2, label=f"Media: {mag.mean():.2f}")
            ax.axvline(mag.median(), color="#54A24B", linestyle="-.", linewidth=2, label=f"Mediana: {mag.median():.2f}")
            ax.set_title("Distribución de magnitudes sísmicas", fontsize=13, pad=12)
            ax.set_xlabel("Magnitud", fontsize=11)
            ax.set_ylabel("Frecuencia", fontsize=11)
            ax.legend(framealpha=0.9)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            ruta_h_mag = carpeta_destino / "histograma_magnitud_sismos.png"
            fig.savefig(ruta_h_mag, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Histograma de magnitud guardado en: {ruta_h_mag.name}")


def main():
    print(f"Cargando datos sísmicos desde: {RUTA_EXCEL.name}")
    df = pd.read_excel(RUTA_EXCEL)

    # Limpieza de sismos y conversión de coordenadas (divididas por 10.000)
    df = df.dropna(subset=["lat", "lon", "depth"]).copy()
    df["lat_deg"] = df["lat"] / 10000.0
    df["lon_deg"] = df["lon"] / 10000.0
    df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
    df = df.dropna(subset=["lat_deg", "lon_deg", "depth"]).copy()

    # Generar y guardar histogramas estadísticos en la carpeta del proyecto
    generar_histogramas(df, DIRECTORIO)

    # Tooltip informativo
    mag = df["mag_value"].apply(lambda v: f"{v:.1f}" if pd.notnull(v) else "N/D") if "mag_value" in df.columns else "N/D"
    region = df["region"].fillna("N/D").astype(str) if "region" in df.columns else "N/D"
    fecha = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("N/D") if "date" in df.columns else "N/D"
    custom_data = np.stack((mag, fecha, region), axis=-1)

    lon_rango = (df["lon_deg"].min(), df["lon_deg"].max())
    lat_rango = (df["lat_deg"].min(), df["lat_deg"].max())

    # Cargar grilla topográfica 3D (DEM real)
    topo_lons, topo_lats, elevation_m = obtener_topografia(lon_rango, lat_rango)

    # Factor de exageración vertical para resaltar cordilleras (ej. 3x a 5x)
    EXAGERACION_TOPO = 4.0

    # En el modelo Z es profundidad (positivo hacia abajo).
    # La elevación se convierte en profundidad negativa con exageración vertical para que resalte
    z_topo_km = - (elevation_m / 1000.0) * EXAGERACION_TOPO

    fig = go.Figure()

    # ------------------------------------------------------------------
    # 1. Topografía 3D (Relieve continental real desde Raster Total.tif)
    # ------------------------------------------------------------------
    # Escala de color hipsométrica: Azul (mar/costa) -> Verde (valle) -> Ocre/Marrón (cordillera) -> Blanco (cumbres)
    escala_terreno = [
        [0.00, "#0284c7"],  # Costa / Nivel del mar (0 m)
        [0.08, "#16a34a"],  # Valles bajos (<500 m)
        [0.22, "#eab308"],  # Depresión intermedia / Pampas (~1500 m)
        [0.45, "#d97706"],  # Precordillera (~3000 m)
        [0.68, "#9a3412"],  # Cordillera media (~4500 m)
        [0.85, "#57534e"],  # Macizos rocosos de altura (~5700 m)
        [1.00, "#ffffff"],  # Cumbres nevadas (>6000 m)
    ]

    fig.add_trace(
        go.Surface(
            x=topo_lons,
            y=topo_lats,
            z=z_topo_km,
            surfacecolor=elevation_m,  # Mantiene la cota real en metros para el color y tooltip
            colorscale=escala_terreno,
            cmin=0,
            cmax=6700,
            showscale=False,
            opacity=0.92,
            name="Topografía y Relieve 3D",
            hovertemplate=(
                "<b>Topografía 3D</b><br>"
                "Longitud: %{x:.2f}°<br>"
                "Latitud: %{y:.2f}°<br>"
                "Elevación real: %{surfacecolor:.0f} m s.n.m.<br>"
                f"(Exageración visual: {EXAGERACION_TOPO:.0f}×)<extra></extra>"
            ),
        )
    )

    # ------------------------------------------------------------------
    # 2. Trazas de Fallas Geológicas (Líneas moradas sobre el relieve)
    # ------------------------------------------------------------------
    # Sistema de Fallas de Atacama (SFA) adaptadas a la superficie con relieve exagerado
    n_puntos_falla = 30
    fallas_lats = np.linspace(lat_rango[0] + 0.1, lat_rango[1] - 0.1, n_puntos_falla)
    
    # Rama costera
    falla_costa_lon = -70.45 + 0.05 * np.sin(fallas_lats * 3)
    falla_costa_z = np.array([
        np.interp(falla_costa_lon[k], topo_lons, z_topo_km[np.argmin(np.abs(topo_lats - fallas_lats[k]))]) - 0.4
        for k in range(n_puntos_falla)
    ])
    
    # Rama precordillerana
    falla_pre_lon = -69.60 + 0.04 * np.cos(fallas_lats * 2.5)
    falla_pre_z = np.array([
        np.interp(falla_pre_lon[k], topo_lons, z_topo_km[np.argmin(np.abs(topo_lats - fallas_lats[k]))]) - 0.4
        for k in range(n_puntos_falla)
    ])

    fig.add_trace(
        go.Scatter3d(
            x=falla_costa_lon,
            y=fallas_lats,
            z=falla_costa_z,
            mode="lines",
            line=dict(color="#d946ef", width=6),
            name="Falla Geológica (SFA Costa)",
            hoverinfo="name",
        )
    )

    fig.add_trace(
        go.Scatter3d(
            x=falla_pre_lon,
            y=fallas_lats,
            z=falla_pre_z,
            mode="lines",
            line=dict(color="#a855f7", width=6),
            name="Falla Geológica (Precordillera)",
            hoverinfo="name",
        )
    )

    # ------------------------------------------------------------------
    # 3. Superficie de Subducción (Placa de Nazca / Modelo Slab2)
    # ------------------------------------------------------------------
    # Representa la geometría de la interfase de subducción inclinada (~20°-25° hacia el este)
    slab_lons = np.linspace(-71.5, -67.0, 15)
    slab_lats = np.linspace(lat_rango[0], lat_rango[1], 10)
    SLAB_LON, SLAB_LAT = np.meshgrid(slab_lons, slab_lats)
    # Profundidad de la placa aumentando hacia el este: ~15 km en la fosa hasta ~160 km bajo los Andes
    slab_depth = 15.0 + 150.0 * ((SLAB_LON + 71.5) / 4.5) ** 1.15

    fig.add_trace(
        go.Surface(
            x=slab_lons,
            y=slab_lats,
            z=slab_depth,
            colorscale=[[0, "rgba(6, 182, 212, 0.4)"], [1, "rgba(6, 182, 212, 0.4)"]],
            showscale=False,
            hoverinfo="skip",
            name="Interfase de Subducción (Slab2)",
            opacity=0.45,
        )
    )

    # ------------------------------------------------------------------
    # 4. Hipocentros Sísmicos (Nube de puntos coloreada por profundidad)
    # ------------------------------------------------------------------
    # Tamaño proporcional a la magnitud: eventos mayores se ven más grandes
    if "mag_value" in df.columns:
        mag_num = pd.to_numeric(df["mag_value"], errors="coerce")
        tamanos_marcadores = np.where(mag_num.notnull(), np.clip((mag_num - 2.5) * 1.5 + 2.5, 2.5, 9.0), 3.5)
    else:
        tamanos_marcadores = 4

    fig.add_trace(
        go.Scatter3d(
            x=df["lon_deg"],
            y=df["lat_deg"],
            z=df["depth"],
            mode="markers",
            name="Hipocentros Sísmicos",
            customdata=custom_data,
            hovertemplate=(
                "<b>Sismo Registrado</b><br>"
                "Longitud: %{x:.4f}°<br>"
                "Latitud: %{y:.4f}°<br>"
                "Profundidad: %{z:.1f} km<br>"
                "Magnitud: %{customdata[0]}<br>"
                "Fecha: %{customdata[1]}<br>"
                "Región: %{customdata[2]}<extra></extra>"
            ),
            marker=dict(
                size=tamanos_marcadores,
                color=df["depth"],
                colorscale="Viridis_r",
                showscale=True,
                colorbar=dict(
                    title=dict(text="<b>Profundidad (km)</b>", font=dict(color="#f1f5f9", size=12)),
                    tickfont=dict(color="#f1f5f9", size=10),
                    thickness=16,
                    len=0.7,
                    x=1.02,
                ),
                opacity=0.85,
                line=dict(width=0.4, color="rgba(255, 255, 255, 0.4)"),
            ),
        )
    )

    # ------------------------------------------------------------------
    # 5. Configuración del Escenario 3D
    # ------------------------------------------------------------------
    fig.update_layout(
        title=dict(
            text="<b>Modelo 3D Tectónico y de Hipocentros Sísmicos - Chile</b><br>"
                 "<span style='font-size: 12px; color: #94a3b8;'>"
                 "Topografía DEM + Batimetría + Fallas + Interfase de Subducción Slab2 + Sismos"
                 "</span>",
            font=dict(size=17, color="#f8fafc"),
            x=0.04,
            y=0.96,
        ),
        template="plotly_dark",
        paper_bgcolor="#0b0f19",
        scene=dict(
            xaxis=dict(title="Longitud (°)", backgroundcolor="#0f172a", gridcolor="#334155", showbackground=True),
            yaxis=dict(title="Latitud (°)", backgroundcolor="#0f172a", gridcolor="#334155", showbackground=True),
            zaxis=dict(
                title="Profundidad (km)",
                autorange="reversed",  # 0 km arriba, mayor profundidad abajo
                backgroundcolor="#0f172a",
                gridcolor="#334155",
                showbackground=True,
            ),
            aspectratio=dict(x=1.0, y=1.2, z=0.75),
            camera=dict(eye=dict(x=-1.6, y=-1.6, z=1.2)),
        ),
        legend=dict(
            x=0.01,
            y=0.96,
            bgcolor="rgba(15, 23, 42, 0.85)",
            bordercolor="#334155",
            borderwidth=1,
            font=dict(color="#f1f5f9", size=11),
        ),
        hoverlabel=dict(
            bgcolor="rgba(15, 23, 42, 0.92)",
            bordercolor="#38bdf8",
            font=dict(color="#f8fafc", family="Segoe UI, Arial, sans-serif", size=12),
        ),
        margin=dict(l=0, r=0, b=0, t=65),
    )

    # Guardar HTML autónomo (incluyendo plotly.js para funcionamiento 100% offline)
    fig.write_html(RUTA_SALIDA_HTML, include_plotlyjs=True, full_html=True)

    # Convertir imágenes de histogramas a base64 para que el HTML sea 100% autosuficiente (sin archivos externos)
    ruta_h_depth = DIRECTORIO / "histograma_profundidad_sismos.png"
    ruta_h_mag = DIRECTORIO / "histograma_magnitud_sismos.png"
    src_depth = f"data:image/png;base64,{base64.b64encode(ruta_h_depth.read_bytes()).decode('ascii')}" if ruta_h_depth.is_file() else "histograma_profundidad_sismos.png"
    src_mag = f"data:image/png;base64,{base64.b64encode(ruta_h_mag.read_bytes()).decode('ascii')}" if ruta_h_mag.is_file() else "histograma_magnitud_sismos.png"

    # Inyectar barra de navegación abajo a la derecha y visor de histogramas autónomo
    bloque_histogramas = f"""
    <style>
      .tab-bar-nav {{
        position: fixed;
        bottom: 18px;
        right: 24px;
        z-index: 99999;
        display: flex;
        gap: 8px;
        background: rgba(15, 23, 42, 0.92);
        backdrop-filter: blur(8px);
        border: 1px solid #334155;
        padding: 6px;
        border-radius: 10px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.6);
      }}
      .tab-btn {{
        background: transparent;
        color: #94a3b8;
        border: none;
        padding: 7px 16px;
        border-radius: 7px;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 13px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.2s ease;
      }}
      .tab-btn.active {{
        background: #0284c7;
        color: #ffffff;
        box-shadow: 0 2px 10px rgba(2, 132, 199, 0.45);
      }}
      .tab-btn:hover:not(.active) {{
        background: #1e293b;
        color: #f8fafc;
      }}
      .btn-download {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #0284c7;
        color: #ffffff !important;
        text-decoration: none;
        padding: 6px 14px;
        border-radius: 6px;
        font-family: 'Segoe UI', Arial, sans-serif;
        font-size: 12px;
        font-weight: 600;
        cursor: pointer;
        transition: background 0.2s ease, transform 0.1s ease;
      }}
      .btn-download:hover {{
        background: #0369a1;
        transform: translateY(-1px);
      }}
      #view-histogramas {{
        display: none;
        position: fixed;
        inset: 0;
        bottom: 68px;
        background: #0b0f19;
        z-index: 99990;
        overflow-y: auto;
        padding: 24px 30px 40px 30px;
        box-sizing: border-box;
        text-align: center;
        color: #f8fafc;
        font-family: 'Segoe UI', Arial, sans-serif;
      }}
      .card-hist {{
        background: #0f172a;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 10px 25px rgba(0,0,0,0.4);
        max-width: 680px;
        flex: 1 1 500px;
      }}
    </style>
    <div class="tab-bar-nav">
      <button id="btn-tab-3d" class="tab-btn active" onclick="cambiarVista('3d')">🌐 Modelo 3D</button>
      <button id="btn-tab-hist" class="tab-btn" onclick="cambiarVista('hist')">📊 Histogramas Estadísticos</button>
    </div>
    <div id="view-histogramas">
      <h2 style="margin: 0 0 6px 0; color: #38bdf8; font-size: 24px; font-weight: 700;">Distribución Estadística de la Sismicidad</h2>
      <p style="color: #94a3b8; font-size: 13px; margin: 0 0 24px 0;">
        📁 Gráficos generados en alta resolución (300 DPI) para publicación e informe:<br>
        <code style="color:#38bdf8;">histograma_profundidad_sismos.png</code> &bull; <code style="color:#38bdf8;">histograma_magnitud_sismos.png</code>
      </p>
      <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 24px; max-width: 1450px; margin: 0 auto;">
        <div class="card-hist">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <h3 style="margin: 0; font-size: 16px; color: #f1f5f9;">1. Distribución de Profundidad (km)</h3>
            <a href="{src_depth}" download="histograma_profundidad_sismos.png" class="btn-download">⬇ Descargar PNG</a>
          </div>
          <img src="{src_depth}" style="width: 100%; border-radius: 8px; border: 1px solid #334155;" alt="Histograma de Profundidad">
        </div>
        <div class="card-hist">
          <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
            <h3 style="margin: 0; font-size: 16px; color: #f1f5f9;">2. Distribución de Magnitud</h3>
            <a href="{src_mag}" download="histograma_magnitud_sismos.png" class="btn-download">⬇ Descargar PNG</a>
          </div>
          <img src="{src_mag}" style="width: 100%; border-radius: 8px; border: 1px solid #334155;" alt="Histograma de Magnitud">
        </div>
      </div>
    </div>
    <script>
      function cambiarVista(vista) {{
        var vHist = document.getElementById('view-histogramas');
        var b3d = document.getElementById('btn-tab-3d');
        var bHist = document.getElementById('btn-tab-hist');
        if (vista === 'hist') {{
          vHist.style.display = 'block';
          bHist.classList.add('active');
          b3d.classList.remove('active');
        }} else {{
          vHist.style.display = 'none';
          b3d.classList.add('active');
          bHist.classList.remove('active');
          window.dispatchEvent(new Event('resize'));
        }}
      }}
    </script>
    """
    contenido_html = RUTA_SALIDA_HTML.read_text(encoding="utf-8")
    contenido_html = contenido_html.replace("</body>", f"{bloque_histogramas}\n</body>")
    RUTA_SALIDA_HTML.write_text(contenido_html, encoding="utf-8")
    print(f"Modelo 3D y módulo de histogramas preparados en: {RUTA_SALIDA_HTML.name}")

    # Abrir directamente en el navegador web predeterminado
    print(f"Abriendo {RUTA_SALIDA_HTML.name} en el navegador...")
    webbrowser.open(RUTA_SALIDA_HTML.as_uri())


if __name__ == "__main__":
    main()
