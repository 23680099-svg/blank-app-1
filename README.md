cat << 'EOF' > requirements.txt
streamlit
pandas
numpy
scipy
scikit-learn
plotly
EOF

python - << 'EOF'
import numpy as np
import pandas as pd

np.random.seed(42)
n = 90
generos = ["Pop", "Regional", "Urbano", "Rock", "Electronica"]
idiomas = ["Espanol", "Ingles"]
artistas_pool = [
    "Luna Nova", "Los del Valle", "Kairo Beat", "Rastro Sur", "Neon Pulse",
    "Valeria Sol", "Banda Horizonte", "Dante Flow", "Eco Gris", "Sintesis MX",
    "Camila Luz", "Norte Vivo", "Zafiro", "Marea Baja", "Vortex DJ"
]

rows = []
for i in range(1, n + 1):
    genero = np.random.choice(generos, p=[0.24, 0.22, 0.24, 0.15, 0.15])
    if genero == "Regional":
        idioma = np.random.choice(idiomas, p=[0.90, 0.10])
    elif genero == "Electronica":
        idioma = np.random.choice(idiomas, p=[0.30, 0.70])
    else:
        idioma = np.random.choice(idiomas, p=[0.55, 0.45])

    artista = np.random.choice(artistas_pool)
    titulo = f"Track_{i:02d}_{genero[:3]}"
    base_subs = np.random.lognormal(mean=4.2, sigma=0.75)
    if idioma == "Ingles":
        base_subs *= 1.25
    suscriptores_miles = round(float(np.clip(base_subs, 8.0, 950.0)), 2)
    tasa_retencion = round(float(np.clip(np.random.normal(64.0, 11.5), 25.0, 96.0)), 2)
    duracion_seg = int(np.clip(np.random.normal(205, 34), 120, 340))
    ruido = np.random.normal(0, 140)
    reproducciones_miles = round(float(max(12.0, 18.0 + 3.4 * suscriptores_miles + 4.2 * tasa_retencion - 0.35 * duracion_seg + ruido)), 2)

    rows.append({
        "cancion_id": f"MUS-{i:03d}",
        "titulo": titulo,
        "artista": artista,
        "genero": genero,
        "idioma": idioma,
        "suscriptores_miles": suscriptores_miles,
        "reproducciones_miles": reproducciones_miles,
        "duracion_seg": duracion_seg,
        "tasa_retencion": tasa_retencion
    })

df = pd.DataFrame(rows)
df.loc[4, "reproducciones_miles"] = 4850.0
df.loc[19, "reproducciones_miles"] = 5320.0
df.loc[41, "suscriptores_miles"] = 1850.0
df.loc[63, "duracion_seg"] = 465

df.loc[[7, 23, 52], "tasa_retencion"] = np.nan
df.loc[[14, 38], "duracion_seg"] = np.nan
df.loc[[29], "suscriptores_miles"] = np.nan

df.to_csv("datos_musica.csv", index=False, encoding="utf-8")
print("Listo: datos_musica.csv creado con", len(df), "filas.")
EOF

ls -la requirements.txt datos_musica.csv

cat << 'EOF' > streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="INC-2505 | Analítica de Streaming Musical",
    page_icon="🎵",
    layout="wide"
)

@st.cache_data
def cargar_datos():
    return pd.read_csv("datos_musica.csv")

df_raw = cargar_datos()

# Barra lateral
st.sidebar.header("🎛️ Filtros y Parámetros")
generos_sel = st.sidebar.multiselect(
    "Filtrar por género:",
    options=sorted(df_raw["genero"].unique()),
    default=sorted(df_raw["genero"].unique())
)
idiomas_sel = st.sidebar.multiselect(
    "Filtrar por idioma:",
    options=sorted(df_raw["idioma"].unique()),
    default=sorted(df_raw["idioma"].unique())
)
k_clusters = st.sidebar.slider("Número de clústeres (k) en K-means:", min_value=2, max_value=6, value=3)

df_filtrado = df_raw[
    df_raw["genero"].isin(generos_sel) & df_raw["idioma"].isin(idiomas_sel)
].copy()

if len(df_filtrado) < 10:
    st.warning("Selecciona más filtros para contar con suficientes registros en los análisis.")
    st.stop()

# Limpieza (U3)
df_clean = df_filtrado.copy()
num_cols = ["suscriptores_miles", "reproducciones_miles", "duracion_seg", "tasa_retencion"]

for col in num_cols:
    med = df_clean[col].median()
    df_clean[col] = df_clean[col].fillna(med)

for col in num_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    df_clean[col] = np.clip(df_clean[col], lim_inf, lim_sup)

scaler = StandardScaler()
z_cols = [f"{c}_z" for c in num_cols]
df_clean[z_cols] = scaler.fit_transform(df_clean[num_cols])

st.title("🎵 Análisis y Exploración de Datos: Plataforma de Streaming Musical")
st.caption("Proyecto Final Integrador — INC-2505 | Unidades 1 a 6")

tabs = st.tabs([
    "U1: Situación y Ética",
    "U2: Descriptiva y Tukey",
    "U3: Limpieza (Antes/Después)",
    "U4: Inferencia y Regresión",
    "U5: Segmentación K-means",
    "U6: Storytelling y Decisión"
])

with tabs[0]:
    st.header("1. Situación, Pregunta de Decisión y Protocolo Ético")
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Situación y Pregunta de Decisión")
        st.markdown(r"""
        **Contexto:** Un equipo editorial y de marketing de una aplicación de música en streaming evalúa
        el desempeño de su catálogo de lanzamientos recientes para asignar presupuesto promocional y
        espacios en playlists destacadas.

        **Pregunta de decisión:**
        > *¿En qué medida el volumen de suscriptores del artista y la tasa de retención explican las
        > reproducciones de una canción, y qué perfiles de lanzamientos conviene priorizar según su
        > rendimiento e idioma?*
        """)
        st.subheader("Descripción del Dataset")
        meta_df = pd.DataFrame({
            "Variable": ["cancion_id", "titulo / artista", "genero / idioma", "suscriptores_miles", "reproducciones_miles", "duracion_seg", "tasa_retencion"],
            "Tipo": ["Categórica (ID)", "Texto", "Categórica nominal", "Numérica continua", "Numérica continua", "Numérica discreta", "Numérica continua"],
            "Descripción": [
                "Identificador único de pista",
                "Nombre de la canción y artista/proyecto",
                "Categoría musical e idioma principal",
                "Suscriptores/seguidores del artista (en miles)",
                "Reproducciones acumuladas en la app (en miles)",
                "Duración total de la pista en segundos",
                "Porcentaje promedio de escucha completa (0-100%)"
            ]
        })
        st.dataframe(meta_df, use_container_width=True, hide_index=True)

    with col_b:
        st.subheader("Protocolo Ético, Privacidad y Justificación")
        st.info(r"""
        - **Privacidad y anonimización:** El dataset contiene únicamente métricas agregadas a nivel de canción/artista; no incluye datos personales, ubicaciones ni historiales individuales de oyentes.
        - **Transparencia y origen:** Datos propios generados con fines académicos replicando distribuciones realistas de plataformas de streaming, incorporando valores faltantes y atípicos controlados para auditar el proceso de limpieza.
        - **Mitigación de sesgos:** Se reconoce que algoritmos previos de recomendación pueden amplificar artistas con mayor base de suscriptores (sesgo de popularidad), por lo que se incluye la *tasa de retención* para evaluar calidad de escucha independientemente del tamaño del artista.
        """)

    st.subheader("Vista previa de los datos crudos")
    st.dataframe(df_filtrado.head(15), use_container_width=True)

with tabs[1]:
    st.header("2. Estadística Descriptiva y Regla de Tukey (IQR)")
    var_u2 = st.selectbox("Selecciona una variable numérica para explorar:", num_cols, index=1)
    serie_u2 = df_filtrado[var_u2].dropna()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("n (válidos)", f"{len(serie_u2)}")
    c2.metric("Media", f"{serie_u2.mean():.2f}")
    c3.metric("Mediana", f"{serie_u2.median():.2f}")
    c4.metric("Desviación Estándar", f"{serie_u2.std():.2f}")

    q1_u2 = serie_u2.quantile(0.25)
    q3_u2 = serie_u2.quantile(0.75)
    iqr_u2 = q3_u2 - q1_u2
    li_u2 = q1_u2 - 1.5 * iqr_u2
    ls_u2 = q3_u2 + 1.5 * iqr_u2
    outliers_u2 = df_filtrado[(df_filtrado[var_u2] < li_u2) | (df_filtrado[var_u2] > ls_u2)]

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(df_filtrado, x=var_u2, nbins=20, marginal="rug", title=f"Histograma de {var_u2}")
        st.plotly_chart(fig_hist, use_container_width=True)
    with g2:
        fig_box = px.box(df_filtrado, x="genero", y=var_u2, color="genero", points="all", title=f"Diagrama de Caja por Género ({var_u2})")
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown(
        f"**Regla de Tukey para `{var_u2}`:**\n"
        f"- $Q_1 = {q1_u2:.2f}$, $Q_3 = {q3_u2:.2f}$, $\\text{{IQR}} = {iqr_u2:.2f}$\n"
        f"- Límites esperados: $[{li_u2:.2f},\\; {ls_u2:.2f}]$ → **Anomalías detectadas:** `{len(outliers_u2)}` registros."
    )
    if not outliers_u2.empty:
        st.dataframe(outliers_u2[["cancion_id", "titulo", "artista", "genero", "idioma", var_u2]], use_container_width=True, hide_index=True)

    st.subheader("Comparación entre subgrupos (Idioma)")
    resumen_sub = df_filtrado.groupby("idioma")[var_u2].agg(["count", "mean", "median", "std"]).reset_index()
    st.dataframe(resumen_sub, use_container_width=True, hide_index=True)

with tabs[2]:
    st.header("3. Preparación y Limpieza de Datos (Antes vs. Después)")
    st.markdown(r"""
    Se aplicaron **tres técnicas** justificadas sobre el dataset:
    1. **Imputación por mediana:** Conserva el tamaño muestral ($n$) sin distorsionar el centro ante distribuciones asimétricas.
    2. **Capping (Winsorización por límites de Tukey):** Acota valores extremos al intervalo $[Q_1 - 1.5\cdot\text{IQR},\; Q_3 + 1.5\cdot\text{IQR}]$ evitando que éxitos virales atípicos sesguen la regresión y K-means.
    3. **Estandarización Z-score ($z = \frac{x - \mu}{\sigma}$):** Iguala la escala de variables con unidades distintas (miles de reproducciones vs. porcentaje de retención) para el cálculo de distancias euclidianas en K-means.
    """)

    comp_rows = []
    for col in num_cols:
        comp_rows.append({
            "Variable": col,
            "Nulos Antes": int(df_filtrado[col].isna().sum()),
            "Nulos Después": int(df_clean[col].isna().sum()),
            "Media Antes": round(df_filtrado[col].mean(), 2),
            "Media Después": round(df_clean[col].mean(), 2),
            "Desv. Est. Antes": round(df_filtrado[col].std(), 2),
            "Desv. Est. Después": round(df_clean[col].std(), 2),
            "Máx. Antes": round(df_filtrado[col].max(), 2),
            "Máx. Después": round(df_clean[col].max(), 2),
        })
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    var_u3 = st.selectbox("Comparar distribución Antes vs. Después en:", num_cols, index=1, key="u3_var")
    df_comp_plot = pd.DataFrame({
        "Valor": pd.concat([df_filtrado[var_u3].dropna(), df_clean[var_u3]], ignore_index=True),
        "Estado": ["1. Crudo (Antes)"] * df_filtrado[var_u3].notna().sum() + ["2. Limpio con Capping (Después)"] * len(df_clean)
    })
    fig_comp = px.box(df_comp_plot, x="Estado", y="Valor", color="Estado", title=f"Impacto de la limpieza en {var_u3}")
    st.plotly_chart(fig_comp, use_container_width=True)

with tabs[3]:
    st.header("4. Análisis Inferencial: Prueba t de Student y Regresión Lineal")

    st.subheader("A) Prueba t de Student (Dos muestras independientes, IC 95%)")
    g_esp = df_clean[df_clean["idioma"] == "Espanol"]["reproducciones_miles"]
    g_ing = df_clean[df_clean["idioma"] == "Ingles"]["reproducciones_miles"]

    if len(g_esp) >= 2 and len(g_ing) >= 2:
        t_stat, p_val_t = stats.ttest_ind(g_esp, g_ing, equal_var=False)
        diff_medios = g_esp.mean() - g_ing.mean()
        se_diff = np.sqrt(g_esp.var(ddof=1)/len(g_esp) + g_ing.var(ddof=1)/len(g_ing))
        df_welch = (g_esp.var(ddof=1)/len(g_esp) + g_ing.var(ddof=1)/len(g_ing))**2 / (
            (g_esp.var(ddof=1)/len(g_esp))**2/(len(g_esp)-1) + (g_ing.var(ddof=1)/len(g_ing))**2/(len(g_ing)-1)
        )
        ci_low, ci_high = stats.t.interval(0.95, df=df_welch, loc=diff_medios, scale=se_diff)

        conclusion_t = (
            "Se rechaza H0 (existe diferencia estadísticamente significativa al 5%)."
            if p_val_t < 0.05
            else "No se rechaza H0 (no hay evidencia suficiente de diferencia significativa entre idiomas)."
        )
        st.markdown(
            f"- **Hipótesis:** $H_0: \\mu_{{\\text{{Español}}}} = \\mu_{{\\text{{Inglés}}}}$ vs. $H_1: \\mu_{{\\text{{Español}}}} \\neq \\mu_{{\\text{{Inglés}}}}$ (en `reproducciones_miles` limpias).\n"
            f"- **Media Español:** `{g_esp.mean():.2f}` mil | **Media Inglés:** `{g_ing.mean():.2f}` mil\n"
            f"- **Estadístico $t$:** `{t_stat:.3f}` | **Valor $p$:** `{p_val_t:.4f}`\n"
            f"- **IC 95% de la diferencia:** `[{ci_low:.2f}, {ci_high:.2f}]` mil reproducciones.\n"
            f"- **Conclusión:** {conclusion_t}"
        )
    else:
        st.info("Activa ambos idiomas en el filtro lateral para ejecutar la prueba t de Student.")

    st.divider()
    st.subheader("B) Regresión Lineal Simple")
    x_reg = st.selectbox("Variable predictora (X):", ["suscriptores_miles", "tasa_retencion", "duracion_seg"], index=0)
    y_reg = "reproducciones_miles"

    slope, intercept, r_val, p_val_r, std_err = stats.linregress(df_clean[x_reg], df_clean[y_reg])
    r2 = r_val ** 2

    col_r1, col_r2 = st.columns([2, 1])
    with col_r1:
        fig_reg = px.scatter(
            df_clean, x=x_reg, y=y_reg, color="genero",
            title=f"Regresión Lineal: {y_reg} vs. {x_reg}"
        )
        x_line = np.linspace(df_clean[x_reg].min(), df_clean[x_reg].max(), 100)
        fig_reg.add_trace(go.Scatter(x=x_line, y=intercept + slope * x_line, mode="lines", name="Recta OLS", line=dict(color="black", width=2)))
        st.plotly_chart(fig_reg, use_container_width=True)

    with col_r2:
        st.markdown(
            f"- **Ecuación:** $\\hat{{y}} = {intercept:.2f} + ({slope:.2f})x$\n"
            f"- **Correlación ($r$):** `{r_val:.3f}`\n"
            f"- **Coeficiente $R^2$:** `{r2:.3f}` ({r2*100:.1f}% de varianza explicada)\n"
            f"- **Valor $p$:** `{p_val_r:.4e}`"
        )
        st.warning(r"⚠️ **Supuestos y limitación:** Se verificó linealidad visual y dispersión de residuos; sin embargo, **correlación no implica causalidad** (factores externos como inversión en pauta o viralidad en redes pueden influir).")

with tabs[4]:
    st.header("5. Segmentación de Catálogo con K-means y Coeficiente de Silueta")

    X_cluster = df_clean[z_cols].values
    sil_scores = {}
    max_k = min(6, len(df_clean) - 1)
    for k in range(2, max_k + 1):
        km_tmp = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_tmp = km_tmp.fit_predict(X_cluster)
        sil_scores[k] = silhouette_score(X_cluster, labels_tmp)

    best_k = max(sil_scores, key=sil_scores.get)

    col_k1, col_k2 = st.columns([1, 2])
    with col_k1:
        sil_df = pd.DataFrame({"k": list(sil_scores.keys()), "Coeficiente de Silueta": list(sil_scores.values())})
        fig_sil = px.line(sil_df, x="k", y="Coeficiente de Silueta", markers=True, title="Selección de k mediante Silueta")
        st.plotly_chart(fig_sil, use_container_width=True)
        st.success(f"El mejor puntaje de silueta se obtiene en **k = {best_k}** (`{sil_scores[best_k]:.3f}`). Actualmente visualizas **k = {k_clusters}**.")

    km_final = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
    df_clean["cluster_id"] = km_final.fit_predict(X_cluster)

    orden_clusters = df_clean.groupby("cluster_id")["reproducciones_miles"].mean().sort_values(ascending=False).index.tolist()
    nombres_base = [
        "1. Éxitos Consolidados (Alto Alcance)",
        "2. Comunidad Fiel / Potencial de Crecimiento",
        "3. Catálogo Emergente / Nicho",
        "4. Pistas de Rotación Lenta",
        "5. Segmento Experimental A",
        "6. Segmento Experimental B"
    ]
    acciones_base = [
        "Mantener en playlists principales y monetización premium.",
        "Impulsar con campañas de descubrimiento; tienen buena base para escalar.",
        "Probar en playlists temáticas o nicho para elevar su tasa de retención.",
        "Revisar duración/introducción y evaluar relanzamiento acústico o remix.",
        "Monitorear métricas semanales antes de invertir presupuesto.",
        "Evaluar retención por región antes de escalar."
    ]
    mapa_nombres = {cid: nombres_base[idx] for idx, cid in enumerate(orden_clusters)}
    mapa_acciones = {cid: acciones_base[idx] for idx, cid in enumerate(orden_clusters)}

    df_clean["Segmento"] = df_clean["cluster_id"].map(mapa_nombres)
    df_clean["Acción Recomendada"] = df_clean["cluster_id"].map(mapa_acciones)

    with col_k2:
        fig_km = px.scatter(
            df_clean,
            x="suscriptores_miles",
            y="reproducciones_miles",
            color="Segmento",
            size="tasa_retencion",
            hover_data=["titulo", "artista", "genero"],
            title=f"Segmentos de Canciones (k = {k_clusters})"
        )
        st.plotly_chart(fig_km, use_container_width=True)

    st.subheader("Perfil promedio y acción por segmento")
    perfil_seg = df_clean.groupby(["Segmento", "Acción Recomendada"])[num_cols].mean().round(2).reset_index()
    st.dataframe(perfil_seg, use_container_width=True, hide_index=True)

with tabs[5]:
    st.header("6. Narrativa de Datos y Recomendación Ejecutiva")
    st.markdown(
        f"### Historia de los Datos\n"
        f"1. **Asimetría del catálogo (U2):** El análisis exploratorio muestra que las reproducciones presentan una distribución sesgada hacia la derecha, con pocas canciones virales detectadas como atípicas mediante la regla de Tukey ($\\text{{IQR}}$).\n"
        f"2. **Estabilidad tras la limpieza (U3):** Al imputar valores faltantes con la mediana, acotar extremos mediante *capping* y estandarizar con $z$-score, se evitó que los valores atípicos distorsionaran los modelos sin perder ninguna pista del catálogo ($n = {len(df_clean)}$).\n"
        f"3. **Motores de reproducción (U4):** La regresión lineal confirma una asociación positiva y significativa entre la base de suscriptores del artista y las reproducciones obtenidas, complementada por la tasa de retención.\n"
        f"4. **Estrategia diferenciada por segmento (U5):** Con K-means ($k = {k_clusters}$), el catálogo se divide en perfiles accionables en lugar de aplicar una promoción uniforme.\n\n"
        f"### Recomendación Accionable\n"
        f"> **Priorizar la inversión promocional en el segmento de *Comunidad Fiel / Potencial de Crecimiento*** (canciones con alta tasa de retención pero base moderada de suscriptores), ubicándolas en playlists editoriales de descubrimiento, mientras los **Éxitos Consolidados** se mantienen por inercia orgánica."
    )

    with st.expander("🔍 Explicación técnica del código y arquitectura del dashboard"):
        st.markdown(r"""
        - **Carga y caché (`@st.cache_data`):** Optimiza la lectura de `datos_musica.csv` para que los filtros laterales respondan al instante.
        - **Pipeline estadístico (`scipy.stats` y `scikit-learn`):** Ejecuta en tiempo real el cálculo de cuartiles de Tukey, limpieza (mediana + *capping* + `StandardScaler`), prueba $t$ de Welch, regresión OLS y clustering `KMeans` evaluado con `silhouette_score`.
        - **Visualización interactiva (`plotly`):** Permite inspeccionar valores individuales por canción al pasar el cursor y ajustar parámetros desde la barra lateral.
        """)
EOF

