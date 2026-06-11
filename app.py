import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from main import compare_with_corpus
from src.file_utils import extract_text_from_upload
from src.report import generate_html_report

st.set_page_config(
    page_title="Mini-Turnitin",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    * { font-family: 'Inter', -apple-system, sans-serif; }

    .stApp {
        background: #f0f2f6;
    }

    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 30px 35px;
        border-radius: 20px;
        margin-bottom: 28px;
        color: white;
        box-shadow: 0 8px 32px rgba(15,12,41,.15);
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(255,255,255,.05) 0%, transparent 70%);
        border-radius: 50%;
    }
    .main-header h1 { margin: 0; font-size: 2.2em; font-weight: 800; letter-spacing: -.5px; }
    .main-header p { margin: 6px 0 0; opacity: .7; font-size: .95em; font-weight: 400; }

    .section-title {
        font-size: 1.1em;
        font-weight: 600;
        color: #1a1a2e;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .metric-card {
        background: white;
        border-radius: 14px;
        padding: 20px 24px;
        box-shadow: 0 1px 3px rgba(0,0,0,.04), 0 4px 16px rgba(0,0,0,.05);
        border-left: 4px solid #302b63;
        margin-bottom: 14px;
        transition: transform .15s, box-shadow .15s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 20px rgba(0,0,0,.08);
    }

    .stButton>button {
        background: linear-gradient(135deg, #302b63, #0f0c29);
        color: white;
        border: none;
        padding: 12px 32px;
        font-weight: 600;
        font-size: .95em;
        border-radius: 10px;
        transition: all .25s;
        letter-spacing: .3px;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(48,43,99,.3);
    }

    .frag-box {
        background: white;
        border-radius: 12px;
        padding: 18px 20px;
        border-left: 4px solid #ffc107;
        margin: 10px 0;
        box-shadow: 0 1px 3px rgba(0,0,0,.04);
        transition: transform .15s;
    }
    .frag-box:hover {
        transform: translateX(4px);
    }

    .score-high { color: #dc3545; font-weight: 700; }
    .score-medium { color: #e67e22; font-weight: 700; }
    .score-low { color: #28a745; font-weight: 700; }

    div[data-testid="stMetricValue"] { font-size: 2em !important; font-weight: 700 !important; }
    div[data-testid="stMetricLabel"] { font-size: .85em !important; color: #666 !important; }
    div[data-testid="stMetricDelta"] { font-size: .8em !important; }

    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255,255,255,.6);
        padding: 4px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 500;
        font-size: .85em;
    }
    .stTabs [aria-selected="true"] {
        background: white !important;
        box-shadow: 0 2px 8px rgba(0,0,0,.08);
    }

    .stTextArea textarea, .stFileUploader {
        border-radius: 10px !important;
        border: 1px solid #e0e0e0 !important;
    }
    .stTextArea textarea:focus {
        border-color: #302b63 !important;
        box-shadow: 0 0 0 3px rgba(48,43,99,.1) !important;
    }

    .sidebar-info {
        background: linear-gradient(135deg, #f8f9ff, #eef0ff);
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 16px;
        border: 1px solid rgba(48,43,99,.08);
    }
    .sidebar-info h3 {
        margin: 0 0 8px;
        font-size: .95em;
        color: #302b63;
    }
    .sidebar-info p {
        margin: 0;
        font-size: .82em;
        color: #555;
        line-height: 1.5;
    }

    .stSpinner > div {
        border-top-color: #302b63 !important;
    }

    footer {
        text-align: center;
        padding: 20px 0 10px;
        font-size: .78em;
        color: #999;
        border-top: 1px solid #eee;
        margin-top: 30px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>📄 Mini-Turnitin</h1>
    <p>Curso PLN · Escuela de Ciencia de Datos · Sistema de Detección de Similitud y Plagio</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="sidebar-info">
        <h3>📌 ¿Cómo funciona?</h3>
        <p>Sube un archivo (PDF, DOCX, TXT) o pega texto para analizar su similitud contra el corpus académico de referencia.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-info">
        <h3>⚙️ Métricas utilizadas</h3>
        <p><strong>Léxico:</strong> TF-IDF + MinHash + n-gramas<br>
        <strong>Semántico:</strong> Sentence-BERT multi-idioma<br>
        <strong>IA:</strong> Perplejidad, Burstiness, Entropía</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-info">
        <h3>📊 Interpretación</h3>
        <p><span style="color:#dc3545;font-weight:600;">● Alto</span> &gt; 75%<br>
        <span style="color:#e67e22;font-weight:600;">● Medio</span> 45-75%<br>
        <span style="color:#28a745;font-weight:600;">● Bajo</span> &lt; 45%</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-info">
        <h3>📁 Corpus</h3>
        <p>Documentos académicos de referencia contra los que se compara el texto ingresado.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div class="sidebar-info">
        <h3>⚙️ Opciones avanzadas</h3>
    </div>
    """, unsafe_allow_html=True)
    model_choice = st.selectbox("Modelo semántico", [
        ("Mini (rápido)", "paraphrase-multilingual-MiniLM-L12-v2"),
        ("MPNet (más preciso)", "paraphrase-multilingual-mpnet-base-v2")
    ], format_func=lambda x: x[0])
    use_cache = st.checkbox("Usar caché de embeddings (mejora velocidad)", value=True)
    st.markdown("""
    <div style='margin-top:8px;color:#555;font-size:.85em;'>
        Selecciona el modelo semántico. MPNet ofrece mayor calidad semántica a costa de memoria.
    </div>
    """, unsafe_allow_html=True)
    # extraer el valor real del selectbox
    model_name = model_choice[1]

col_left, col_right = st.columns([1, 1.2], gap="large")

with col_left:
    st.markdown('<div class="section-title">📥 Documento del alumno</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Sube un archivo (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed"
    )
    pasted_text = st.text_area(
        "O pega el texto aquí",
        height=180,
        placeholder="Pega el contenido del documento..."
    )
    doc_text = ""
    input_source = None
    if uploaded_file is not None:
        with st.spinner("Extrayendo texto del archivo..."):
            doc_text = extract_text_from_upload(uploaded_file)
        input_source = uploaded_file.name
        st.success(f"📎 Archivo cargado: **{uploaded_file.name}** ({len(doc_text):,} caracteres)")
    elif pasted_text.strip():
        doc_text = pasted_text.strip()
        input_source = "Texto pegado"
        char_count = len(doc_text)
        word_count = len(doc_text.split())
        st.info(f"📝 Texto cargado: {char_count:,} caracteres · ~{word_count} palabras")

with col_right:
    if doc_text:
        st.markdown('<div class="section-title">📊 Vista previa del documento</div>', unsafe_allow_html=True)
        preview = doc_text[:800]
        st.markdown(f'<div style="background:white;padding:16px;border-radius:12px;max-height:220px;overflow-y:auto;font-size:.88em;line-height:1.6;box-shadow:0 1px 3px rgba(0,0,0,.04);">{preview}{"..." if len(doc_text) > 800 else ""}</div>', unsafe_allow_html=True)

st.divider()

col_btn, col_status = st.columns([1, 2])
with col_btn:
    analyze_btn = st.button("🔍 Analizar similitud contra corpus", use_container_width=True, type="primary")

if analyze_btn:
    if not doc_text:
        st.error("⚠️ Debes subir un archivo o pegar texto para analizar.")
        st.stop()

    status_placeholder = st.empty()
    with st.status("⏳ Comparando contra corpus...", expanded=True) as status:
        st.write("📖 Cargando corpus de documentos...")
        config = {"model_name": model_name, "use_cache": use_cache}
        results = compare_with_corpus(doc_text, config=config)
        if not results:
            st.warning("No se encontraron documentos en el corpus para comparar.")
            st.stop()
        st.write("✅ Corpus cargado")
        st.write("📊 Calculando métricas de similitud...")
        st.write("🤖 Analizando probabilidad de texto generado por IA...")
        status.update(label="✅ Análisis completado", state="complete", expanded=False)

    best = results[0]
    nivel_color_map = {"Alto": "score-high", "Medio": "score-medium", "Bajo": "score-low"}

    tab_resumen, tab_metricas, tab_fragmentos, tab_ia, tab_tabla = st.tabs([
        "📊 Resumen", "📈 Métricas detalladas", "🔍 Fragmentos", "🤖 Detección IA", "📋 Tabla completa"
    ])

    with tab_resumen:
        col1, col2, col3, col4 = st.columns(4)
        pct = best["score_final"] * 100
        delta_color = "inverse" if best["nivel"] == "Alto" else "normal" if best["nivel"] == "Medio" else "normal"
        col1.metric("Score Final", f"{pct:.1f}%", delta=best["nivel"], delta_color=delta_color)
        col2.metric("Similitud Léxica", f"{best['score_lexico']*100:.1f}%")
        col3.metric("Similitud Semántica", f"{best['score_semantico']*100:.1f}%")
        col4.metric("Probabilidad IA", f"{best['analisis_ia']['score']*100:.1f}%")

        st.markdown("### 🎯 Mejor coincidencia en corpus")
        border_c = "#dc3545" if best['nivel'] == "Alto" else "#ffc107" if best['nivel'] == "Medio" else "#28a745"
        st.markdown(f"""
        <div class="metric-card" style="border-left-color: {border_c};">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                <div>
                    <span style="font-size:.85em;color:#666;">Documento</span>
                    <div style="font-size:1.3em;font-weight:600;margin-top:2px;">{best['doc_name']}</div>
                </div>
                <div style="text-align:right;">
                    <span style="font-size:.85em;color:#666;">Score de similitud</span>
                    <div style="font-size:2.5em;font-weight:800;color:{border_c};line-height:1;">
                        {pct:.1f}%
                    </div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📊 Comparación de métricas")
        fig = go.Figure()
        scores = {
            "TF-IDF": best["score_tfidf"],
            "MinHash": best["score_minhash"],
            "Semántico": best["score_semantico"],
            "Sem. Multi-nivel": best["score_semantico_multinivel"],
            "Léxico Ensemble": best["score_lexico"],
        }
        colors = ["#3498db", "#9b59b6", "#2ecc71", "#1abc9c", "#e67e22"]
        fig.add_trace(go.Bar(
            x=list(scores.keys()),
            y=[v * 100 for v in scores.values()],
            marker_color=colors,
            text=[f"{v*100:.1f}%" for v in scores.values()],
            textposition="outside",
            textfont=dict(size=12, family="Inter"),
            hovertemplate="%{x}: %{y:.1f}%<extra></extra>"
        ))
        fig.update_layout(
            title=None,
            yaxis=dict(title="Porcentaje", range=[0, 105], gridcolor="#f0f0f0"),
            height=350,
            margin=dict(l=20, r=20, t=10, b=20),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab_metricas:
        st.markdown("### 📈 Métricas por documento en corpus")
        df_rows = []
        for r in results:
            df_rows.append({
                "Documento": r["doc_name"],
                "Final": f"{r['score_final']*100:.1f}%",
                "Léxico": f"{r['score_lexico']*100:.1f}%",
                "TF-IDF": f"{r['score_tfidf']*100:.1f}%",
                "MinHash": f"{r['score_minhash']*100:.1f}%",
                "Semántico": f"{r['score_semantico']*100:.1f}%",
                "Multi-nivel": f"{r['score_semantico_multinivel']*100:.1f}%",
                "Nivel": r["nivel"],
                "IA": f"{r['analisis_ia']['score']*100:.1f}%",
            })
        df = pd.DataFrame(df_rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.markdown("### 📊 Distribución de scores finales")
        fig2 = px.bar(
            x=[r["doc_name"] for r in results],
            y=[r["score_final"] * 100 for r in results],
            color=[r["nivel"] for r in results],
            color_discrete_map={"Alto": "#dc3545", "Medio": "#ffc107", "Bajo": "#28a745"},
            labels={"x": "Documento", "y": "Score Final (%)", "color": "Nivel"},
            text=[f"{r['score_final']*100:.1f}%" for r in results],
        )
        fig2.update_traces(
            textposition="outside",
            textfont=dict(size=11, family="Inter"),
            hovertemplate="%{x}<br>Score: %{y:.1f}%<br>Nivel: %{marker.color}<extra></extra>"
        )
        fig2.update_layout(
            height=350,
            showlegend=True,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
            title=None,
            yaxis=dict(gridcolor="#f0f0f0"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with tab_fragmentos:
        st.markdown("### 🔍 Fragmentos con alta similitud")
        st.markdown('<p style="color:#666;font-size:.88em;">Fragmentos más similares entre el documento del alumno y los documentos del corpus.</p>', unsafe_allow_html=True)
        frags_all = []
        for r in results:
            for f in r["fragmentos_similares"]:
                f["doc_name"] = r["doc_name"]
                frags_all.append(f)
        frags_all.sort(key=lambda x: -x["score"])

        if frags_all:
            for frag in frags_all[:10]:
                frag_pct = frag["score"] * 100
                border_c = "#dc3545" if frag_pct > 85 else "#ffc107" if frag_pct > 70 else "#ffc107"
                if frag_pct > 85:
                    level_tag = '<span style="background:#dc3545;color:white;padding:2px 10px;border-radius:10px;font-size:.75em;font-weight:600;">Alta</span>'
                elif frag_pct > 70:
                    level_tag = '<span style="background:#ffc107;color:#333;padding:2px 10px;border-radius:10px;font-size:.75em;font-weight:600;">Media</span>'
                else:
                    level_tag = '<span style="background:#28a745;color:white;padding:2px 10px;border-radius:10px;font-size:.75em;font-weight:600;">Moderada</span>'
                st.markdown(f"""
                <div class="frag-box" style="border-left-color:{border_c};">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                        <div>
                            <strong>📌 {frag['doc_name']}</strong>
                            <span style="margin-left:8px;">{level_tag}</span>
                        </div>
                        <strong style="color:{border_c};font-size:1.1em;">{frag_pct:.1f}% similitud</strong>
                    </div>
                    <div style="font-size:.9em;">
                        <div style="background:#f5f7fa;padding:10px 12px;border-radius:8px;margin-bottom:6px;border-left:3px solid #302b63;">
                            <span style="color:#888;font-size:.8em;font-weight:600;">📝 ALUMNO</span>
                            <div style="margin-top:3px;">{frag['frag_doc1'][:180]}{'...' if len(frag['frag_doc1']) > 180 else ''}</div>
                        </div>
                        <div style="background:#f5f7fa;padding:10px 12px;border-radius:8px;border-left:3px solid #e67e22;">
                            <span style="color:#888;font-size:.8em;font-weight:600;">📚 CORPUS</span>
                            <div style="margin-top:3px;">{frag['frag_doc2'][:180]}{'...' if len(frag['frag_doc2']) > 180 else ''}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("✅ No se encontraron fragmentos con alta similitud semántica.")

    with tab_ia:
        ia = best["analisis_ia"]
        icolor = "#dc3545" if "IA" in ia["label"] else "#28a745" if "humano" in ia["label"].lower() else "#ffc107"
        st.markdown("### 🤖 Análisis de detección de IA")
        st.markdown('<p style="color:#666;font-size:.88em;">Evaluación de probabilidad de que el texto haya sido generado por inteligencia artificial.</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:white;border-radius:16px;padding:30px;box-shadow:0 1px 3px rgba(0,0,0,.04),0 4px 16px rgba(0,0,0,.05);">
            <div style="text-align:center;margin-bottom:25px;">
                <span style="display:inline-block;padding:10px 28px;border-radius:24px;background:{icolor};color:white;font-weight:600;font-size:1.15em;letter-spacing:.3px;">
                    {ia['label']}
                </span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;">
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Probabilidad IA</div>
                    <div style="font-size:2em;font-weight:800;color:{icolor};">{ia['score']*100:.1f}%</div>
                </div>
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Perplejidad</div>
                    <div style="font-size:1.6em;font-weight:700;">{ia['perplexity']}</div>
                </div>
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Burstiness</div>
                    <div style="font-size:1.6em;font-weight:700;">{ia['burstiness']}</div>
                </div>
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Repetitividad</div>
                    <div style="font-size:1.6em;font-weight:700;">{ia['repetitiveness']}</div>
                </div>
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Entropía</div>
                    <div style="font-size:1.6em;font-weight:700;">{ia['entropy']}</div>
                </div>
                <div style="background:#f8f9fa;padding:20px;border-radius:12px;text-align:center;">
                    <div style="font-size:.8em;color:#888;margin-bottom:6px;font-weight:500;">Variabilidad PPL</div>
                    <div style="font-size:1.6em;font-weight:700;">{ia['ppl_variability']}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with tab_tabla:
        st.markdown("### 📋 Comparación completa contra corpus")
        st.dataframe(df, use_container_width=True, hide_index=True)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Descargar CSV",
                csv,
                "resultados_mini_turnitin.csv",
                "text/csv",
                use_container_width=True,
            )
        with col_dl2:
            html_report = generate_html_report(best)
            st.download_button(
                "📥 Descargar informe HTML (mejor coincidencia)",
                html_report,
                "informe_mini_turnitin.html",
                "text/html",
                use_container_width=True,
            )

st.markdown("""
<footer>
    Mini-Turnitin · Curso PLN · Escuela de Ciencia de Datos
</footer>
""", unsafe_allow_html=True)
