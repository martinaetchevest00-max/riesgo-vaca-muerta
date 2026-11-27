"""
Riesgo hídrico y de viento — Vaca Muerta
========================================
App web en Streamlit. Para correrla (desde la carpeta donde está este archivo):

    streamlit run app.py

Datos:
- Pozos: pozos_vaca_muerta.csv (lo genera preparar_datos.py desde NoConvencional.xlsx)
- Lluvia y viento: Open-Meteo (pronóstico hasta 15 días adelante, o histórico desde 1940)
- Caudal de ríos: Open-Meteo Flood API (modelo GloFAS)
- El Niño: índice ONI de NOAA (Climate Prediction Center)
"""
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Riesgo hídrico · Vaca Muerta", page_icon="🌧️", layout="wide")

CARPETA = Path(__file__).parent
ARCHIVO_POZOS = CARPETA / "pozos_vaca_muerta.csv"
TAMANIO_CELDA = 0.25  # grados (~25 km): se pide la lluvia por celda, no por pozo

URL_PRONOSTICO = "https://api.open-meteo.com/v1/forecast"
URL_HISTORICO = "https://archive-api.open-meteo.com/v1/archive"
URL_CAUDAL = "https://flood-api.open-meteo.com/v1/flood"
URL_ONI = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"

# Niveles de riesgo por lluvia acumulada (mm) en la ventana elegida.
# La zona es árida (~150-200 mm/año): 25 mm en pocos días ya corta caminos de tierra.
NIVELES = [
    ("Bajo", 0, 10, [46, 160, 67]),
    ("Moderado", 10, 25, [240, 190, 40]),
    ("Alto", 25, 50, [240, 120, 30]),
    ("Muy alto", 50, 1e9, [200, 30, 30]),
]
# Niveles por ráfaga máxima de viento (km/h). Por encima de ~60 km/h se suelen
# suspender maniobras con grúas, montaje de equipos y transporte de cargas altas.
NIVELES_VIENTO = [
    ("Calmo", 0, 40, [46, 160, 67]),
    ("Moderado", 40, 60, [240, 190, 40]),
    ("Fuerte", 60, 80, [240, 120, 30]),
    ("Muy fuerte", 80, 1e9, [200, 30, 30]),
]

# Trazados APROXIMADOS de los ríos principales (lat, lon)
RIOS = {
    "Río Neuquén": [(-37.38, -70.27), (-37.95, -69.85), (-38.20, -69.35), (-38.35, -68.95),
                    (-38.40, -68.75), (-38.60, -68.40), (-38.83, -68.13), (-38.97, -68.03)],
    "Río Limay": [(-40.05, -70.07), (-39.55, -69.35), (-39.27, -68.75), (-39.01, -68.43),
                  (-38.96, -68.23), (-38.97, -68.03)],
    "Río Negro": [(-38.97, -68.03), (-39.04, -67.58), (-39.10, -67.00), (-39.30, -66.30)],
    "Río Colorado": [(-36.85, -69.85), (-37.05, -69.70), (-37.39, -68.93), (-37.60, -68.30),
                     (-37.85, -67.78), (-38.20, -67.20), (-38.60, -66.00)],
}

# Trazados APROXIMADOS de las rutas principales de acceso a Vaca Muerta (lat, lon)
RUTAS = {
    "RP 7 · Neuquén – Añelo": [(-38.95, -68.06), (-38.83, -68.13), (-38.72, -68.20), (-38.63, -68.30),
                                (-38.50, -68.55), (-38.35, -68.79)],
    "RN 151 · Cipolletti – Catriel": [(-38.93, -67.99), (-38.72, -68.16), (-38.45, -68.05),
                                      (-38.15, -67.90), (-37.88, -67.79)],
    "Corredor Añelo – Rincón de los Sauces": [(-38.35, -68.79), (-38.05, -68.90), (-37.75, -68.95),
                                              (-37.39, -68.93)],
    "RN 22 · Neuquén – Plaza Huincul": [(-38.95, -68.06), (-38.97, -68.40), (-38.93, -68.75),
                                        (-38.93, -69.21)],
}

# Puntos de control de caudal sobre los ríos
PUNTOS_RIO = pd.DataFrame([
    ("Neuquén en Chos Malal", -37.38, -70.27),
    ("Neuquén en Centenario", -38.83, -68.13),
    ("Limay en Plottier", -38.96, -68.23),
    ("Negro en Gral. Roca", -39.04, -67.58),
    ("Colorado en Rincón de los Sauces", -37.39, -68.93),
    ("Colorado en Catriel", -37.88, -67.79),
], columns=["nombre", "lat", "lon"])

ESTACIONES = {"DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
              "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12}


# ----------------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------------
def clasificar(valor, niveles):
    for nombre, desde, hasta, color in niveles:
        if desde <= valor < hasta:
            return nombre, color
    return niveles[-1][0], niveles[-1][3]


def hexa(color):
    return "#{:02x}{:02x}{:02x}".format(*color)


DIAS_SEMANA = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def dia_es(d):
    return f"{DIAS_SEMANA[d.weekday()]} {d:%d/%m}"


def miles(n):
    return f"{n:,.0f}".replace(",", ".")


def a_celda(valor):
    return round(round(valor / TAMANIO_CELDA) * TAMANIO_CELDA, 4)


def interpolar(puntos, paso=0.05):
    """Agrega puntos intermedios a un trazado para poder colorearlo por tramos."""
    salida = [puntos[0]]
    for (la1, lo1), (la2, lo2) in zip(puntos[:-1], puntos[1:]):
        n = max(1, int(np.hypot(la2 - la1, lo2 - lo1) / paso))
        for k in range(1, n + 1):
            salida.append((la1 + (la2 - la1) * k / n, lo1 + (lo2 - lo1) * k / n))
    return salida


# ----------------------------------------------------------------------------
# Datos de pozos
# ----------------------------------------------------------------------------
@st.cache_data
def cargar_pozos():
    if ARCHIVO_POZOS.exists():
        return pd.read_csv(ARCHIVO_POZOS), False
    # Si todavía no está el CSV, la app arranca con pozos de ejemplo
    rng = np.random.default_rng(42)
    zonas = [("Loma Campana", -38.25, -68.75), ("Fortín de Piedra", -38.45, -68.95),
             ("La Amarga Chica", -38.20, -68.95), ("Bajo del Choique", -37.95, -69.05),
             ("Aguada Pichana", -38.40, -68.45), ("Rincón de los Sauces", -37.45, -69.05)]
    filas = []
    for i in range(400):
        nombre, la, lo = zonas[i % len(zonas)]
        filas.append({
            "idpozo": 100000 + i, "sigla": f"EJ-{i:04d}", "empresa": f"Empresa {chr(65 + i % 5)}",
            "area": nombre, "provincia": "Neuquén", "tipopozo": "Petrolífero",
            "estado": "Extracción Efectiva",
            "lat": la + rng.normal(0, 0.06), "lon": lo + rng.normal(0, 0.06),
            "prod_pet_12m": rng.gamma(2, 3000), "prod_gas_12m": rng.gamma(2, 2000), "prod_agua_12m": 0,
        })
    return pd.DataFrame(filas), True


# ----------------------------------------------------------------------------
# Consultas externas
# ----------------------------------------------------------------------------
def _pedir(url, lats, lons, params):
    """Pide datos para muchas coordenadas, en tandas de 50."""
    resultados = []
    for i in range(0, len(lats), 50):
        p = dict(params,
                 latitude=",".join(f"{x:.4f}" for x in lats[i:i + 50]),
                 longitude=",".join(f"{x:.4f}" for x in lons[i:i + 50]))
        r = requests.get(url, params=p, timeout=40)
        r.raise_for_status()
        js = r.json()
        resultados.extend(js if isinstance(js, list) else [js])
    return resultados


@st.cache_data(ttl=3600, show_spinner="Consultando lluvia y viento en Open-Meteo...")
def clima_por_celda(celdas, inicio, fin):
    """Tabla celda x día con lluvia (mm) y ráfaga máxima (km/h)."""
    hoy = date.today()
    url = URL_PRONOSTICO if inicio >= hoy - timedelta(days=80) else URL_HISTORICO
    params = {"daily": "precipitation_sum,wind_gusts_10m_max,temperature_2m_max",
              "timezone": "America/Argentina/Buenos_Aires",
              "start_date": inicio.isoformat(), "end_date": fin.isoformat()}
    respuestas = _pedir(url, [c[0] for c in celdas], [c[1] for c in celdas], params)
    filas = []
    for celda, js in zip(celdas, respuestas):
        d = js["daily"]
        vacio = [None] * len(d["time"])
        rafagas = d.get("wind_gusts_10m_max") or vacio
        temps = d.get("temperature_2m_max") or vacio
        for dia, mm, raf, tmax in zip(d["time"], d["precipitation_sum"], rafagas, temps):
            filas.append({"celda_lat": celda[0], "celda_lon": celda[1], "dia": dia,
                          "mm": mm if mm is not None else 0.0,
                          "rafaga": raf if raf is not None else 0.0,
                          "tmax": tmax if tmax is not None else np.nan})
    return pd.DataFrame(filas), ("pronóstico" if url == URL_PRONOSTICO else "histórico")


@st.cache_data(ttl=3600, show_spinner="Consultando caudal de ríos...")
def estado_rios(fecha):
    """Compara el caudal del día con el del último año en cada punto de control."""
    inicio = fecha - timedelta(days=365)
    params = {"daily": "river_discharge", "start_date": inicio.isoformat(), "end_date": fecha.isoformat()}
    respuestas = _pedir(URL_CAUDAL, PUNTOS_RIO["lat"].tolist(), PUNTOS_RIO["lon"].tolist(), params)
    salida = PUNTOS_RIO.copy()
    caudales, percentiles = [], []
    for js in respuestas:
        serie = pd.Series(js["daily"]["river_discharge"], dtype="float").dropna()
        if serie.empty:
            caudales.append(np.nan)
            percentiles.append(np.nan)
            continue
        valor = serie.iloc[-1]
        caudales.append(valor)
        percentiles.append((serie <= valor).mean() * 100)
    salida["caudal_m3s"] = caudales
    salida["percentil"] = percentiles
    salida["estado"] = pd.cut(salida["percentil"], [-1, 75, 90, 101],
                              labels=["Normal", "Alto", "Crecida"]).astype(object).fillna("Sin dato")
    return salida


@st.cache_data(ttl=86400, show_spinner="Consultando el índice de El Niño (NOAA)...")
def cargar_oni():
    """Índice Oceánico de El Niño (ONI): anomalía de temperatura del Pacífico ecuatorial."""
    r = requests.get(URL_ONI, timeout=30)
    r.raise_for_status()
    oni = pd.read_csv(StringIO(r.text), sep=r"\s+")
    oni.columns = [c.strip().upper() for c in oni.columns]
    oni["fecha"] = pd.to_datetime(dict(year=oni["YR"], month=oni["SEAS"].map(ESTACIONES), day=1))
    oni["fase"] = np.select([oni["ANOM"] >= 0.5, oni["ANOM"] <= -0.5], ["El Niño", "La Niña"], "Neutral")
    return oni


@st.cache_data(ttl=86400, show_spinner="Calculando la lluvia normal de la zona...")
def lluvia_historica(lat, lon):
    """Serie diaria de lluvia desde 1995 en un punto (para comparar con lo normal)."""
    fin = date.today() - timedelta(days=10)
    params = {"daily": "precipitation_sum", "timezone": "America/Argentina/Buenos_Aires",
              "start_date": "1995-01-01", "end_date": fin.isoformat()}
    js = _pedir(URL_HISTORICO, [lat], [lon], params)[0]
    return pd.Series(js["daily"]["precipitation_sum"], index=pd.to_datetime(js["daily"]["time"]),
                     dtype="float").fillna(0)


def lluvia_normal(serie, fecha, ventana):
    """Promedio de la lluvia caída en las mismas fechas de años anteriores."""
    totales = []
    for anio in range(serie.index.min().year, fecha.year + 1):
        try:
            fin = fecha.replace(year=anio)
        except ValueError:  # 29 de febrero
            fin = date(anio, 2, 28)
        if fin == fecha or pd.Timestamp(fin) > serie.index.max():
            continue
        ini = fin - timedelta(days=ventana - 1)
        totales.append(serie[pd.Timestamp(ini):pd.Timestamp(fin)].sum())
    return (float(np.mean(totales)), len(totales)) if totales else (np.nan, 0)


# ----------------------------------------------------------------------------
# Estilo visual: la paleta cambia según el clima del día consultado
# ----------------------------------------------------------------------------
TEMAS = {
    "tormenta": dict(emoji="⛈️", nombre="Tormenta", g1="#141e30", g2="#243b55", g3="#4a6fa5",
                     acento="#4a6fa5", fondo="#e9eef5", lat1="#141e30", lat2="#2c4a6e"),
    "lluvia": dict(emoji="🌧️", nombre="Día de lluvia", g1="#0b2545", g2="#13315c", g3="#3e7cb1",
                   acento="#3e7cb1", fondo="#edf3fa", lat1="#0b2545", lat2="#1d4e89"),
    "viento": dict(emoji="💨", nombre="Viento fuerte", g1="#2f3e46", g2="#52796f", g3="#84a98c",
                   acento="#52796f", fondo="#eff4f1", lat1="#2f3e46", lat2="#3f5e5a"),
    "calor": dict(emoji="🔥", nombre="Día caluroso", g1="#7f1d1d", g2="#c2410c", g3="#f59e0b",
                  acento="#ea580c", fondo="#fff6ec", lat1="#7f1d1d", lat2="#b4410f"),
    "frio": dict(emoji="❄️", nombre="Día frío", g1="#0c4a6e", g2="#0284c7", g3="#7dd3fc",
                 acento="#0284c7", fondo="#f0f8ff", lat1="#0c4a6e", lat2="#0369a1"),
    "templado": dict(emoji="🌤️", nombre="Día templado", g1="#1e6091", g2="#168aad", g3="#76c893",
                     acento="#168aad", fondo="#f2f9f7", lat1="#184e77", lat2="#1a759f"),
    "clasico": dict(emoji="🌄", nombre="Atardecer patagónico", g1="#1d3557", g2="#2a6f97", g3="#e07a2f",
                    acento="#e07a2f", fondo="#f6f7f9", lat1="#1d3557", lat2="#2a4f75"),
}


def elegir_tema(mm_dia, rafaga, tmax):
    """Decide la paleta según el clima del día (prioridad: lluvia > viento > calor > frío)."""
    if mm_dia >= 15:
        return "tormenta"
    if mm_dia >= 2:
        return "lluvia"
    if rafaga >= 60:
        return "viento"
    if not np.isnan(tmax) and tmax >= 30:
        return "calor"
    if not np.isnan(tmax) and tmax <= 10:
        return "frio"
    return "templado"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
h1, h2, h3, h4, h5, h6, p, label, li, .hero, .tarjeta, .paso, .leyenda,
div[data-testid="stMarkdownContainer"], button[data-baseweb="tab"] p {font-family: 'Poppins', sans-serif !important;}

.stApp {background: __FONDO__;}
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}

/* Encabezado */
.hero {
    background: linear-gradient(120deg, __G1__ 0%, __G2__ 55%, __G3__ 100%);
    border-radius: 22px; padding: 30px 36px; color: white; margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px rgba(15,30,50,.18); position: relative; overflow: hidden;
}
.hero .clima-emoji {position: absolute; right: 30px; top: 8px; font-size: 6rem; opacity: .9;
                    animation: flotar 4s ease-in-out infinite;}
@keyframes flotar {0%,100% {transform: translateY(0);} 50% {transform: translateY(-8px);}}
.hero h1 {color: white; font-size: 2.2rem; font-weight: 700; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: rgba(255,255,255,.88); font-size: 1.02rem; margin: 0; max-width: 75%;}
.hero .chips {margin-top: 16px;}
.hero .chip {
    display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
    border-radius: 999px; padding: 5px 13px; margin: 0 6px 6px 0; font-size: .85rem; backdrop-filter: blur(4px);
}
.hero .chip.clima {background: rgba(255,255,255,.95); color: __G1__; font-weight: 600;}

/* Tarjetas */
.tarjeta {
    background: white; border-radius: 16px; padding: 16px 18px; height: 100%;
    box-shadow: 0 2px 8px rgba(15,30,50,.07); border-left: 6px solid var(--c);
    transition: transform .2s ease, box-shadow .2s ease;
}
.tarjeta:hover {transform: translateY(-4px); box-shadow: 0 10px 22px rgba(15,30,50,.14);}
.tarjeta .num {font-size: 2rem; font-weight: 700; color: #1f2a37; line-height: 1.15;}
.tarjeta .txt {font-size: .88rem; color: #5b6b7b;}
.tarjeta .rango {font-size: .78rem; color: var(--c); font-weight: 600; letter-spacing: .02em;}

/* Pestañas tipo botón */
div[data-baseweb="tab-list"] {gap: 8px;}
button[data-baseweb="tab"] {
    background: white; border-radius: 999px !important; padding: 6px 18px !important;
    box-shadow: 0 1px 4px rgba(15,30,50,.08); transition: all .2s ease;
}
button[data-baseweb="tab"]:hover {transform: translateY(-2px);}
button[data-baseweb="tab"][aria-selected="true"] {background: __ACENTO__;}
button[data-baseweb="tab"][aria-selected="true"] p {color: white !important; font-weight: 600;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none;}

/* Barra lateral */
section[data-testid="stSidebar"] {background: linear-gradient(180deg, __LAT1__ 0%, __LAT2__ 100%);}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span {color: white;}
section[data-testid="stSidebar"] div[data-baseweb="select"] *,
section[data-testid="stSidebar"] div[data-baseweb="input"] *,
section[data-testid="stSidebar"] div[data-baseweb="base-input"] *,
section[data-testid="stSidebar"] div[data-testid="stDateInput"] *,
section[data-testid="stSidebar"] input {
    color: #1f2a37 !important; -webkit-text-fill-color: #1f2a37 !important;
}
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] div[data-baseweb="input"],
section[data-testid="stSidebar"] div[data-baseweb="base-input"],
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {background-color: white !important;}
section[data-testid="stSidebar"] div[data-testid="stDateInput"] label,
section[data-testid="stSidebar"] div[data-testid="stDateInput"] label * {
    color: white !important; -webkit-text-fill-color: white !important;
}
.logo-lateral {text-align: center; padding: 8px 0 14px 0; border-bottom: 1px solid rgba(255,255,255,.2);
               margin-bottom: 10px;}
.logo-lateral .ico {font-size: 2.6rem;}
.logo-lateral .tit {font-weight: 700; font-size: 1.1rem; color: white;}
.logo-lateral .sub {font-size: .78rem; color: rgba(255,255,255,.75);}

/* Botones y controles */
div[data-testid="stDownloadButton"] button {background: __ACENTO__; border: none; border-radius: 999px;
                                            color: white; transition: transform .2s ease;}
div[data-testid="stDownloadButton"] button:hover {transform: translateY(-2px); color: white;}
div[role="slider"] {background-color: __ACENTO__ !important;}

/* Otros */
.leyenda {display: flex; flex-wrap: wrap; gap: 16px; font-size: .88rem; color: #3d4b59; margin-top: 8px;
          background: white; padding: 10px 16px; border-radius: 12px; box-shadow: 0 1px 4px rgba(15,30,50,.06);}
.leyenda span.punto {display: inline-block; width: 12px; height: 12px; border-radius: 50%;
                     margin-right: 6px; vertical-align: middle;}
.leyenda span.linea {display: inline-block; width: 22px; height: 4px; border-radius: 2px;
                     margin-right: 6px; vertical-align: middle;}
.paso {background: white; border-radius: 16px; padding: 16px 18px; height: 100%;
       box-shadow: 0 2px 8px rgba(15,30,50,.07); transition: transform .2s ease;}
.paso:hover {transform: translateY(-4px);}
.paso .n {display: inline-block; width: 32px; height: 32px; border-radius: 50%; background: __ACENTO__;
          color: white; font-weight: 700; text-align: center; line-height: 32px; margin-bottom: 8px;}
.pie {text-align: center; color: #7a8794; font-size: .8rem; margin-top: 2rem;}
</style>
"""


def aplicar_tema(tema):
    css = CSS
    for clave in ["g1", "g2", "g3", "acento", "fondo", "lat1", "lat2"]:
        css = css.replace(f"__{clave.upper()}__", tema[clave])
    st.markdown(css, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Barra lateral
# ----------------------------------------------------------------------------
pozos, es_ejemplo = cargar_pozos()
hoy = date.today()

st.sidebar.markdown("<div class='logo-lateral'><div class='ico'>🛢️🌧️</div>"
                    "<div class='tit'>Riesgo Vaca Muerta</div>"
                    "<div class='sub'>Lluvia · Viento · Ríos · Rutas</div></div>", unsafe_allow_html=True)
st.sidebar.markdown("## 🔎 Consulta")
fecha = st.sidebar.date_input("📅 Fecha", value=hoy, min_value=date(1990, 1, 1),
                              max_value=hoy + timedelta(days=15), format="DD/MM/YYYY",
                              help="Podés elegir fechas pasadas o hasta 15 días adelante (pronóstico).")
ventana = st.sidebar.slider("🌧️ Días de lluvia acumulada", 1, 7, 3,
                            help="Los caminos de tierra se ven afectados por la lluvia de varios días seguidos.")
empresas = sorted(pozos["empresa"].dropna().unique())
filtro_emp = st.sidebar.multiselect("🏢 Empresa", empresas, placeholder="Todas las empresas")
if filtro_emp:
    pozos = pozos[pozos["empresa"].isin(filtro_emp)]
if pozos.empty:
    st.warning("No hay pozos para ese filtro.")
    st.stop()

siglas = sorted(pozos["sigla"].dropna().astype(str).unique())
pozo_buscado = st.sidebar.selectbox("🔍 Buscar pozo por sigla", siglas, index=None,
                                    placeholder="Escribí la sigla...")

st.sidebar.markdown("## 🗺️ Mapa")
modo = st.sidebar.radio("Colorear pozos por", ["🌧️ Lluvia", "💨 Viento"], horizontal=True)
estilo = st.sidebar.radio("Estilo del mapa", ["Claro", "Oscuro", "Calles"], horizontal=True)
ver_rutas = st.sidebar.toggle("Mostrar rutas", value=True)
ver_rios = st.sidebar.toggle("Mostrar ríos y caudales", value=True)
st.sidebar.markdown("## 🎨 Apariencia")
colores_clima = st.sidebar.toggle("Colores según el clima del día", value=True,
                                  help="La paleta cambia según el clima de la fecha elegida: "
                                       "azul si llueve, naranja si hace calor, celeste si hace frío...")

# ----------------------------------------------------------------------------
# Cálculo del riesgo
# ----------------------------------------------------------------------------
pozos = pozos.copy()
pozos["celda_lat"] = pozos["lat"].apply(a_celda)
pozos["celda_lon"] = pozos["lon"].apply(a_celda)

# Tramos de ruta (cada tramo toma la lluvia de su celda)
tramos = []
for nombre_ruta, pts in RUTAS.items():
    densos = interpolar(pts)
    for (la1, lo1), (la2, lo2) in zip(densos[:-1], densos[1:]):
        tramos.append({"ruta": nombre_ruta, "path": [[lo1, la1], [lo2, la2]],
                       "celda_lat": a_celda((la1 + la2) / 2), "celda_lon": a_celda((lo1 + lo2) / 2)})
tramos = pd.DataFrame(tramos)

celdas = set(zip(pozos["celda_lat"], pozos["celda_lon"]))
if ver_rutas:
    celdas |= set(zip(tramos["celda_lat"], tramos["celda_lon"]))
celdas = tuple(sorted(celdas))

inicio = fecha - timedelta(days=ventana - 1)
try:
    clima, fuente = clima_por_celda(celdas, inicio, fecha)
except Exception as e:
    st.error(f"No se pudo consultar el clima en Open-Meteo ({e}). Probá de nuevo en unos minutos.")
    st.stop()

resumen = clima.groupby(["celda_lat", "celda_lon"], as_index=False).agg(mm=("mm", "sum"),
                                                                        rafaga=("rafaga", "max"))
pozos = pozos.merge(resumen, on=["celda_lat", "celda_lon"], how="left").fillna({"mm": 0, "rafaga": 0})
pozos["riesgo"] = pozos["mm"].apply(lambda v: clasificar(v, NIVELES)[0])
pozos["color_lluvia"] = pozos["mm"].apply(lambda v: clasificar(v, NIVELES)[1])
pozos["viento"] = pozos["rafaga"].apply(lambda v: clasificar(v, NIVELES_VIENTO)[0])
pozos["color_viento"] = pozos["rafaga"].apply(lambda v: clasificar(v, NIVELES_VIENTO)[1])
pozos["nombre"] = "🛢️ " + pozos["sigla"].astype(str) + " · " + pozos["empresa"].astype(str)
pozos["detalle"] = (pozos["area"].astype(str)
                    + "<br>🌧️ Lluvia: <b>" + pozos["mm"].round(1).astype(str) + " mm</b> → " + pozos["riesgo"]
                    + "<br>💨 Ráfaga: <b>" + pozos["rafaga"].round(0).astype(int).astype(str) + " km/h</b> → "
                    + pozos["viento"])

tramos = tramos.merge(resumen, on=["celda_lat", "celda_lon"], how="left").fillna({"mm": 0, "rafaga": 0})
tramos["riesgo"] = tramos["mm"].apply(lambda v: clasificar(v, NIVELES)[0])
tramos["color"] = tramos["mm"].apply(lambda v: clasificar(v, NIVELES)[1])
tramos["nombre"] = "🛣️ " + tramos["ruta"]
tramos["detalle"] = ("Lluvia en el tramo: <b>" + tramos["mm"].round(1).astype(str) + " mm</b><br>Riesgo: <b>"
                     + tramos["riesgo"] + "</b><br><i>Trazado aproximado</i>")

rios_estado = None
if ver_rios:
    try:
        rios_estado = estado_rios(fecha)
    except Exception:
        rios_estado = None

try:
    oni = cargar_oni()
    ultimo_oni = oni.iloc[-1]
except Exception:
    oni, ultimo_oni = None, None

# Lluvia normal para estas fechas (en el centro de la zona consultada)
lluvia_zona = float(pozos["mm"].mean())
try:
    serie_hist = lluvia_historica(a_celda(pozos["lat"].mean()), a_celda(pozos["lon"].mean()))
    normal, anios_normal = lluvia_normal(serie_hist, fecha, ventana)
except Exception:
    normal, anios_normal = np.nan, 0

# Clima del día elegido (promedio de la zona) -> paleta de colores
del_dia = clima[clima["dia"] == fecha.isoformat()]
del_dia = del_dia[del_dia.set_index(["celda_lat", "celda_lon"]).index.isin(
    list(zip(pozos["celda_lat"], pozos["celda_lon"])))]
mm_dia = float(del_dia["mm"].mean()) if not del_dia.empty else 0.0
raf_dia = float(del_dia["rafaga"].mean()) if not del_dia.empty else 0.0
tmax_dia = float(del_dia["tmax"].mean()) if not del_dia.empty and del_dia["tmax"].notna().any() else np.nan
clave_tema = elegir_tema(mm_dia, raf_dia, tmax_dia) if colores_clima else "clasico"
tema = TEMAS[clave_tema]
aplicar_tema(tema)
clima_tema = TEMAS[elegir_tema(mm_dia, raf_dia, tmax_dia)]
texto_temp = f" · 🌡️ {tmax_dia:.0f} °C" if not np.isnan(tmax_dia) else ""
texto_clima = (f"{clima_tema['emoji']} {clima_tema['nombre']}{texto_temp} · 💧 {mm_dia:.1f} mm"
               f" · 💨 {raf_dia:.0f} km/h")

# ----------------------------------------------------------------------------
# Encabezado
# ----------------------------------------------------------------------------
tipo_dato = "🔮 Pronóstico" if fecha >= hoy else ("📚 Dato histórico" if fuente == "histórico"
                                                  else "🛰️ Dato reciente")
chip_nino = f"<span class='chip'>🌊 {ultimo_oni['fase']} ({ultimo_oni['ANOM']:+.1f} °C)</span>" \
    if ultimo_oni is not None else ""
st.markdown(f"""
<div class="hero">
  <div class="clima-emoji">{clima_tema['emoji']}</div>
  <h1>🛢️ Riesgo hídrico en Vaca Muerta</h1>
  <p>Anticipá el estado de caminos, ríos y operaciones según la lluvia y el viento en cada zona de pozos.</p>
  <div class="chips">
    <span class="chip clima">{texto_clima}</span>
    <span class="chip">📅 {inicio:%d/%m/%Y} → {fecha:%d/%m/%Y}</span>
    <span class="chip">{tipo_dato}</span>
    <span class="chip">🛢️ {miles(len(pozos))} pozos</span>
    <span class="chip">🏢 {pozos['empresa'].nunique()} empresas</span>
    {chip_nino}
  </div>
</div>
""", unsafe_allow_html=True)

if es_ejemplo:
    st.warning("Estás viendo **pozos de ejemplo**. Subí `pozos_vaca_muerta.csv` junto a la app para ver los reales.")

# Tarjetas de riesgo (cambian según el modo elegido)
if modo.endswith("Lluvia"):
    niveles_mostrar, columna, unidad, texto = NIVELES, "riesgo", "mm", "pozos con riesgo"
else:
    niveles_mostrar, columna, unidad, texto = NIVELES_VIENTO, "viento", "km/h", "pozos con viento"
conteo = pozos[columna].value_counts()
EMOJI_NIVEL = ["🟢", "🟡", "🟠", "🔴"]
for i, (col, (nombre, desde, hasta, color)) in enumerate(zip(st.columns(4), niveles_mostrar)):
    rango = f"≥ {desde:.0f} {unidad}" if hasta > 1e8 else f"{desde:.0f} a {hasta:.0f} {unidad}"
    col.markdown(f"""
    <div class="tarjeta" style="--c:{hexa(color)}">
      <div class="rango">{EMOJI_NIVEL[i]} {nombre.upper()} · {rango}</div>
      <div class="num">{miles(conteo.get(nombre, 0))}</div>
      <div class="txt">{texto} {nombre.lower()}</div>
    </div>""", unsafe_allow_html=True)

st.write("")
# Tarjetas de contexto: El Niño, lluvia vs normal, viento
c1, c2, c3 = st.columns(3)
if ultimo_oni is not None:
    color_fase = {"El Niño": "#c81e1e", "La Niña": "#286ec8"}.get(ultimo_oni["fase"], "#7a8794")
    c1.markdown(f"""
    <div class="tarjeta" style="--c:{color_fase}">
      <div class="rango">🌊 FENÓMENO ENSO · {ultimo_oni['SEAS']} {ultimo_oni['YR']}</div>
      <div class="num">{ultimo_oni['fase']}</div>
      <div class="txt">Anomalía del Pacífico: {ultimo_oni['ANOM']:+.1f} °C (índice ONI, NOAA)</div>
    </div>""", unsafe_allow_html=True)
else:
    c1.info("No se pudo consultar el índice de El Niño.")

if anios_normal:
    if normal < 0.5:
        frase = "En estas fechas casi no suele llover"
        color_n = "#e07a2f" if lluvia_zona >= 5 else "#2ea043"
    else:
        relacion = lluvia_zona / normal
        frase = (f"{relacion:.1f} veces lo normal" if relacion >= 1.15 else
                 "Similar a lo normal" if relacion >= 0.85 else f"{relacion * 100:.0f}% de lo normal")
        color_n = "#c81e1e" if relacion >= 2 else "#e07a2f" if relacion >= 1.15 else "#2ea043"
    c2.markdown(f"""
    <div class="tarjeta" style="--c:{color_n}">
      <div class="rango">📈 LLUVIA VS. LO NORMAL</div>
      <div class="num">{lluvia_zona:.1f} mm</div>
      <div class="txt">{frase} (promedio {normal:.1f} mm en estas fechas, {anios_normal} años)</div>
    </div>""", unsafe_allow_html=True)
else:
    c2.info("No se pudo calcular la lluvia normal para estas fechas.")

raf_max = float(pozos["rafaga"].max())
nivel_raf, color_raf = clasificar(raf_max, NIVELES_VIENTO)
c3.markdown(f"""
<div class="tarjeta" style="--c:{hexa(color_raf)}">
  <div class="rango">💨 RÁFAGA MÁXIMA EN LA ZONA</div>
  <div class="num">{raf_max:.0f} km/h</div>
  <div class="txt">Viento {nivel_raf.lower()} · {miles((pozos['rafaga'] >= 60).sum())} pozos con ráfagas ≥ 60 km/h</div>
</div>""", unsafe_allow_html=True)

st.write("")
tab_mapa, tab_7d, tab_nino, tab_analisis, tab_ayuda = st.tabs(
    ["🗺️ Mapa", "📅 Próximos 7 días", "🌊 El Niño", "📊 Análisis", "❓ Cómo usar"])

# ----------------------------------------------------------------------------
# Pestaña Mapa
# ----------------------------------------------------------------------------
with tab_mapa:
    pozos["color"] = pozos["color_lluvia"] if modo.endswith("Lluvia") else pozos["color_viento"]
    capas = []
    if ver_rios:
        trazados = pd.DataFrame([{"nombre": "🌊 " + n, "detalle": "Trazado aproximado",
                                  "path": [[lo, la] for la, lo in pts]} for n, pts in RIOS.items()])
        capas.append(pdk.Layer("PathLayer", data=trazados, get_path="path", get_color=[40, 110, 200],
                               width_min_pixels=4, rounded=True, pickable=True))
    if ver_rutas:
        capas.append(pdk.Layer("PathLayer", data=tramos, get_path="path", get_color=[60, 60, 60],
                               width_min_pixels=9, rounded=True, pickable=False))
        capas.append(pdk.Layer("PathLayer", data=tramos, get_path="path", get_color="color",
                               width_min_pixels=5, rounded=True, pickable=True))
    capas.append(pdk.Layer("ScatterplotLayer", data=pozos, get_position=["lon", "lat"], get_fill_color="color",
                           get_radius=600, radius_min_pixels=3, radius_max_pixels=9, opacity=0.85,
                           pickable=True, auto_highlight=True))
    if ver_rios and rios_estado is not None:
        colores = {"Normal": [40, 110, 200], "Alto": [240, 120, 30], "Crecida": [200, 30, 30]}
        rios_mapa = rios_estado.copy()
        rios_mapa["color"] = rios_mapa["estado"].map(colores).apply(
            lambda c: c if isinstance(c, list) else [150, 150, 150])
        rios_mapa["nombre"] = "📍 " + rios_mapa["nombre"]
        rios_mapa["detalle"] = ("Caudal: <b>" + rios_mapa["caudal_m3s"].round(0).astype(str)
                                + " m³/s</b><br>Estado: <b>" + rios_mapa["estado"] + "</b>")
        capas.append(pdk.Layer("ScatterplotLayer", data=rios_mapa, get_position=["lon", "lat"],
                               get_fill_color="color", get_line_color=[255, 255, 255], stroked=True,
                               line_width_min_pixels=2, get_radius=3000, radius_min_pixels=8, pickable=True))

    if pozo_buscado:
        elegido = pozos[pozos["sigla"].astype(str) == pozo_buscado].iloc[0]
        capas.append(pdk.Layer("ScatterplotLayer", data=pd.DataFrame([elegido]), get_position=["lon", "lat"],
                               filled=False, stroked=True, get_line_color=[29, 53, 87],
                               line_width_min_pixels=3, get_radius=1200, radius_min_pixels=16))
        vista = pdk.ViewState(latitude=float(elegido["lat"]), longitude=float(elegido["lon"]), zoom=11.5)
        st.success(f"**{elegido['sigla']}** · {elegido['empresa']} · área {elegido['area']}  \n"
                   f"🌧️ {elegido['mm']:.1f} mm → riesgo **{elegido['riesgo']}** · "
                   f"💨 ráfaga {elegido['rafaga']:.0f} km/h → viento **{elegido['viento']}** · "
                   f"estado: {elegido['estado']}")
    else:
        vista = pdk.ViewState(latitude=float(pozos["lat"].mean()), longitude=float(pozos["lon"].mean()),
                              zoom=7.3)

    estilos = {"Claro": "light", "Oscuro": "dark", "Calles": "road"}
    tooltip = {"html": "<b>{nombre}</b><br>{detalle}",
               "style": {"backgroundColor": "#1d3557", "color": "white", "fontSize": "13px",
                         "borderRadius": "8px", "padding": "8px 10px"}}
    st.pydeck_chart(pdk.Deck(layers=capas, initial_view_state=vista, map_provider="carto",
                             map_style=estilos[estilo], tooltip=tooltip),
                    use_container_width=True, height=580)

    items = "".join(f"<span><span class='punto' style='background:{hexa(c)}'></span>{n}</span>"
                    for n, _d, _h, c in niveles_mostrar)
    if ver_rutas:
        items += "<span><span class='linea' style='background:#3c3c3c'></span>Rutas (color = lluvia)</span>"
    if ver_rios:
        items += "<span><span class='linea' style='background:#286ec8'></span>Ríos</span>"
    st.markdown(f"<div class='leyenda'>{items}</div>", unsafe_allow_html=True)
    st.caption("Pasá el mouse sobre un pozo, una ruta o un punto de río para ver el detalle. "
               "Los trazados de rutas y ríos son aproximados.")

# ----------------------------------------------------------------------------
# Pestaña Próximos 7 días
# ----------------------------------------------------------------------------
with tab_7d:
    st.markdown(f"#### 📅 Pronóstico desde hoy ({hoy:%d/%m}) hasta el {hoy + timedelta(days=6):%d/%m}")
    st.caption(f"Cada día muestra la lluvia acumulada de los {ventana} días previos, igual que en el mapa. "
               "No depende de la fecha elegida en la barra lateral.")
    try:
        celdas_pozos = tuple(sorted(set(zip(pozos["celda_lat"], pozos["celda_lon"]))))
        pron, _f = clima_por_celda(celdas_pozos, hoy - timedelta(days=ventana - 1), hoy + timedelta(days=6))
        pron = pron.sort_values(["celda_lat", "celda_lon", "dia"])
        pron["acum"] = pron.groupby(["celda_lat", "celda_lon"])["mm"].transform(
            lambda s: s.rolling(ventana, min_periods=1).sum())
        pron = pron[pd.to_datetime(pron["dia"]).dt.date >= hoy]

        por_pozo = pozos[["idpozo", "area", "celda_lat", "celda_lon"]].merge(pron, on=["celda_lat", "celda_lon"])
        por_pozo["riesgo"] = por_pozo["acum"].apply(lambda v: clasificar(v, NIVELES)[0])
        por_pozo["dia"] = pd.to_datetime(por_pozo["dia"])

        dominio = [n for n, *_r in NIVELES]
        escala = alt.Scale(domain=dominio, range=[hexa(c) for *_r, c in NIVELES])

        # Días a evitar
        criticos = por_pozo[por_pozo["riesgo"].isin(["Alto", "Muy alto"])].groupby("dia")["idpozo"].nunique()
        ventosos = pron.groupby("dia")["rafaga"].max()
        dias_viento = [pd.Timestamp(d) for d, v in ventosos.items() if v >= 60]
        if criticos.empty and not dias_viento:
            st.success("✅ No se esperan días críticos por lluvia ni por viento en la próxima semana.")
        else:
            if not criticos.empty:
                lista = ", ".join(f"**{dia_es(d)}** ({miles(n)} pozos)" for d, n in criticos.items())
                st.error(f"🌧️ Días con riesgo alto de lluvia: {lista}. Conviene evitar mover equipos por caminos de tierra.")
            if dias_viento:
                st.warning("💨 Días con ráfagas ≥ 60 km/h: "
                           + ", ".join(f"**{dia_es(d)}**" for d in dias_viento)
                           + ". Precaución con grúas, montaje de equipos y cargas altas.")

        izq, der = st.columns([3, 2], gap="large")
        with izq:
            conteo_dia = por_pozo.groupby(["dia", "riesgo"], as_index=False)["idpozo"].count()
            graf = (alt.Chart(conteo_dia).mark_bar()
                    .encode(x=alt.X("dia:T", title=None, axis=alt.Axis(format="%d/%m")),
                            y=alt.Y("idpozo:Q", title="Cantidad de pozos"),
                            color=alt.Color("riesgo:N", scale=escala, title="Riesgo"),
                            order=alt.Order("riesgo:N"),
                            tooltip=[alt.Tooltip("dia:T", format="%d/%m"), "riesgo",
                                     alt.Tooltip("idpozo:Q", title="pozos")])
                    .properties(height=300, title="Pozos por nivel de riesgo cada día"))
            st.altair_chart(graf, use_container_width=True)
        with der:
            diario = pron.groupby("dia", as_index=False).agg(mm=("mm", "max"), rafaga=("rafaga", "max"))
            diario["dia"] = pd.to_datetime(diario["dia"])
            base = alt.Chart(diario).encode(x=alt.X("dia:T", title=None, axis=alt.Axis(format="%d/%m")))
            barras = base.mark_bar(color="#2a6f97", opacity=.8).encode(
                y=alt.Y("mm:Q", title="Lluvia máx. del día (mm)"))
            linea = base.mark_line(color="#e07a2f", point=True, strokeWidth=3).encode(
                y=alt.Y("rafaga:Q", title="Ráfaga máx. (km/h)"))
            st.altair_chart(alt.layer(barras, linea).resolve_scale(y="independent")
                            .properties(height=300, title="Lluvia (barras) y viento (línea)"),
                            use_container_width=True)

        st.markdown("##### 🏞️ Áreas más comprometidas día por día")
        area_dia = por_pozo.groupby(["area", "dia"], as_index=False)["acum"].max()
        top_areas = area_dia.groupby("area")["acum"].max().nlargest(12).index
        area_dia = area_dia[area_dia["area"].isin(top_areas)]
        area_dia["riesgo"] = area_dia["acum"].apply(lambda v: clasificar(v, NIVELES)[0])
        calor = (alt.Chart(area_dia).mark_rect(cornerRadius=4)
                 .encode(x=alt.X("dia:T", title=None, axis=alt.Axis(format="%d/%m")),
                         y=alt.Y("area:N", title=None, sort=list(top_areas)),
                         color=alt.Color("riesgo:N", scale=escala, title="Riesgo"),
                         tooltip=["area", alt.Tooltip("dia:T", format="%d/%m"),
                                  alt.Tooltip("acum:Q", title="mm acumulados", format=".1f"), "riesgo"])
                 .properties(height=32 * len(top_areas)))
        texto_celda = calor.mark_text(fontSize=11, color="#1f2a37").encode(
            text=alt.Text("acum:Q", format=".0f"), color=alt.value("#1f2a37"))
        st.altair_chart(calor + texto_celda, use_container_width=True)
    except Exception as e:
        st.error(f"No se pudo obtener el pronóstico de los próximos días ({e}).")

# ----------------------------------------------------------------------------
# Pestaña El Niño
# ----------------------------------------------------------------------------
with tab_nino:
    if oni is None:
        st.error("No se pudo consultar el índice ONI de NOAA. Probá de nuevo más tarde.")
    else:
        st.markdown("#### 🌊 ¿Estamos en año Niño?")
        st.markdown(
            f"El último dato disponible (**{ultimo_oni['SEAS']} {ultimo_oni['YR']}**) indica fase "
            f"**{ultimo_oni['fase']}**, con una anomalía de **{ultimo_oni['ANOM']:+.1f} °C** en el Pacífico "
            "ecuatorial. Se considera **El Niño** cuando la anomalía supera **+0,5 °C** y **La Niña** cuando "
            "baja de **−0,5 °C**.")
        desde_anio = st.slider("Mostrar desde el año", 1950, int(oni["YR"].max()) - 2, 2010)
        oni_v = oni[oni["YR"] >= desde_anio]
        escala_fase = alt.Scale(domain=["El Niño", "Neutral", "La Niña"], range=["#c81e1e", "#aab4bf", "#286ec8"])
        barras = (alt.Chart(oni_v).mark_bar()
                  .encode(x=alt.X("fecha:T", title=None), y=alt.Y("ANOM:Q", title="Anomalía ONI (°C)"),
                          color=alt.Color("fase:N", scale=escala_fase, title="Fase"),
                          tooltip=["SEAS", "YR", alt.Tooltip("ANOM:Q", format="+.1f"), "fase"]))
        umbrales = alt.Chart(pd.DataFrame({"y": [0.5, -0.5]})).mark_rule(strokeDash=[5, 4], color="#5b6b7b") \
            .encode(y="y:Q")
        st.altair_chart((barras + umbrales).properties(height=320), use_container_width=True)

        st.markdown("""
**¿Por qué importa para Vaca Muerta?** En años **Niño**, el norte de la Patagonia suele recibir
**más lluvias de primavera y verano** que lo normal, con tormentas fuertes que cortan caminos de tierra,
anegan locaciones y generan crecidas en cañadones y arroyos. En años **Niña** suele pasar lo contrario:
temporadas más secas. Por eso, conocer la fase del ENSO ayuda a planificar con meses de anticipación,
y el pronóstico diario de esta app permite afinar día por día.
""")
        st.caption("Fuente: NOAA Climate Prediction Center, índice ONI (media móvil de 3 meses).")

# ----------------------------------------------------------------------------
# Pestaña Análisis
# ----------------------------------------------------------------------------
with tab_analisis:
    escala = alt.Scale(domain=[n for n, *_r in NIVELES], range=[hexa(c) for *_r, c in NIVELES])
    izq, der = st.columns([3, 2], gap="large")
    with izq:
        st.markdown("#### 🏞️ Áreas con más lluvia")
        por_area = (pozos.groupby("area", as_index=False)
                    .agg(pozos=("idpozo", "count"), lluvia_mm=("mm", "max"), rafaga=("rafaga", "max"),
                         empresas=("empresa", "nunique"))
                    .sort_values("lluvia_mm", ascending=False))
        por_area["riesgo"] = por_area["lluvia_mm"].apply(lambda v: clasificar(v, NIVELES)[0])
        graf = (alt.Chart(por_area.head(15)).mark_bar(cornerRadiusEnd=4)
                .encode(x=alt.X("lluvia_mm:Q", title="Lluvia acumulada (mm)"),
                        y=alt.Y("area:N", sort="-x", title=None),
                        color=alt.Color("riesgo:N", scale=escala, title="Riesgo"),
                        tooltip=["area", "pozos", alt.Tooltip("lluvia_mm", format=".1f"), "riesgo"])
                .properties(height=420))
        st.altair_chart(graf, use_container_width=True)

    with der:
        st.markdown("#### 📆 Lluvia día por día")
        diaria = clima.groupby("dia", as_index=False)["mm"].max()
        diaria["dia"] = pd.to_datetime(diaria["dia"])
        graf_dia = (alt.Chart(diaria).mark_bar(color="#2a6f97", cornerRadiusEnd=4)
                    .encode(x=alt.X("dia:T", title=None, axis=alt.Axis(format="%d/%m")),
                            y=alt.Y("mm:Q", title="Máximo en la zona (mm)"),
                            tooltip=[alt.Tooltip("dia:T", format="%d/%m/%Y"), alt.Tooltip("mm:Q", format=".1f")])
                    .properties(height=200))
        st.altair_chart(graf_dia, use_container_width=True)

        st.markdown("#### 🌊 Estado de los ríos")
        if rios_estado is not None:
            st.dataframe(rios_estado[["nombre", "caudal_m3s", "percentil", "estado"]].round(1),
                         hide_index=True, use_container_width=True,
                         column_config={"nombre": "Punto", "caudal_m3s": "Caudal (m³/s)",
                                        "percentil": st.column_config.ProgressColumn(
                                            "Comparado con el año", min_value=0, max_value=100, format="%d%%"),
                                        "estado": "Estado"})
            st.caption("Neuquén y Limay están regulados por represas.")
        else:
            st.info("Activá *Mostrar ríos y caudales* en la barra lateral para ver este dato.")

    if ver_rutas:
        st.markdown("#### 🛣️ Estado de las rutas")
        por_ruta = (tramos.groupby("ruta", as_index=False).agg(lluvia_max=("mm", "max"), rafaga=("rafaga", "max")))
        por_ruta["riesgo"] = por_ruta["lluvia_max"].apply(lambda v: clasificar(v, NIVELES)[0])
        st.dataframe(por_ruta, hide_index=True, use_container_width=True,
                     column_config={"ruta": "Ruta (trazado aproximado)",
                                    "lluvia_max": st.column_config.NumberColumn("Lluvia máx. en el trayecto (mm)",
                                                                                format="%.1f"),
                                    "rafaga": st.column_config.NumberColumn("Ráfaga máx. (km/h)", format="%.0f"),
                                    "riesgo": "Riesgo"})

    st.markdown("#### 📋 Detalle por área")
    st.dataframe(por_area, hide_index=True, use_container_width=True,
                 column_config={"area": "Área", "pozos": "Pozos", "empresas": "Empresas",
                                "lluvia_mm": st.column_config.NumberColumn("Lluvia (mm)", format="%.1f"),
                                "rafaga": st.column_config.NumberColumn("Ráfaga (km/h)", format="%.0f"),
                                "riesgo": "Riesgo"})
    st.download_button("⬇️ Descargar pozos con su riesgo (CSV)",
                       pozos.drop(columns=["color", "color_lluvia", "color_viento", "detalle", "nombre"])
                       .to_csv(index=False).encode("utf-8"),
                       file_name=f"riesgo_vaca_muerta_{fecha:%Y%m%d}.csv", mime="text/csv", type="primary")

# ----------------------------------------------------------------------------
# Pestaña Cómo usar
# ----------------------------------------------------------------------------
with tab_ayuda:
    pasos = [
        ("📅 Elegí la fecha", "En la barra lateral. Puede ser del pasado o hasta 15 días adelante (pronóstico)."),
        ("🌧️ Definí los días", "Cuántos días de lluvia sumar hasta esa fecha. Más días = más agua acumulada."),
        ("🏢 Filtrá o buscá", "Elegí tu empresa o buscá un pozo por su sigla para ir directo a él."),
        ("🗺️ Leé el mapa", "Pozos y rutas coloreados por riesgo. Podés cambiar a modo viento."),
        ("📅 Mirá la semana", "La pestaña de 7 días te marca qué días conviene evitar mover equipos."),
    ]
    for col, (i, (titulo, texto)) in zip(st.columns(5), enumerate(pasos, 1)):
        col.markdown(f"<div class='paso'><div class='n'>{i}</div><h5>{titulo}</h5><p>{texto}</p></div>",
                     unsafe_allow_html=True)
    st.write("")
    st.markdown("""
**¿Cómo se calcula el riesgo por lluvia?** Se suma la lluvia de los días elegidos en cada zona (celdas de ~25 km)
y se clasifica según los niveles de las tarjetas. Como la región es árida (unos 150–200 mm por año),
25 mm en pocos días ya pueden volver intransitables los caminos de tierra y las bardas.

**¿Y el viento?** Se toma la ráfaga máxima del período. Por encima de 60 km/h se suelen suspender maniobras
con grúas, montaje de equipos de perforación y transporte de cargas altas.

**¿Y los ríos?** Se compara el caudal del día con el del último año: si está entre el 10 % más alto se marca
como *crecida*.

**¿Qué es "lo normal"?** El promedio de lluvia en las mismas fechas de todos los años desde 1995, en el centro
de la zona consultada.

**Fuentes:** pozos de la Secretaría de Energía (datos.energia.gob.ar) · lluvia, viento y caudales de
[Open-Meteo](https://open-meteo.com) (modelo GloFAS para ríos) · índice ONI de
[NOAA](https://www.cpc.ncep.noaa.gov/products/analysis_monitoring/ensostuff/ONI_v5.php).
""")

st.markdown(f"<div class='pie'>{tema['emoji']} Riesgo hídrico en Vaca Muerta · TP Curso IA · "
            "Datos: Secretaría de Energía, Open-Meteo y NOAA</div>", unsafe_allow_html=True)
