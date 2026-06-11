from datetime import datetime

def _bar(val: float, width: int = 25) -> str:
    filled = int(val * width)
    return "█" * filled + "░" * (width - filled)

def _color(val: float) -> str:
    if val > 0.75:
        return "\033[91m"
    elif val > 0.45:
        return "\033[93m"
    return "\033[92m"

_RESET = "\033[0m"

def generate_report(result: dict) -> str:
    lines = []
    lines.append("=" * 60)
    lines.append("                INFORME MINI-TURNITIN")
    lines.append("                Sistema de Detección de Plagio")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"  Documento analizado:  {result.get('doc_name', 'N/A')}")
    lines.append("")
    lines.append("  ┌─ RESULTADO GLOBAL ─────────────────────────────┐")
    f = result["score_final"]
    c = _color(f)
    lines.append(f"  │ Score final:          {c}{f*100:>5.1f}%{_RESET}            │")
    lines.append(f"  │ Nivel de similitud:   {c}{result['nivel']}{_RESET}               │")
    lines.append(f"  │ {_bar(f)} │")
    lines.append("  └────────────────────────────────────────────────┘")
    lines.append("")
    lines.append("  ┌─ DESGLOSE DE MÉTRICAS ─────────────────────────┐")
    lines.append(f"  │ Léxico (TF-IDF + CharNGram + MinHash):   {result['score_lexico']*100:>5.1f}%       │")
    lines.append(f"  │   ├ TF-IDF:                                {result['score_tfidf']*100:>5.1f}%    │")
    lines.append(f"  │   └ MinHash:                               {result['score_minhash']*100:>5.1f}%    │")
    lines.append(f"  │ Semántico (Sentence-BERT):                 {result['score_semantico']*100:>5.1f}%       │")
    lines.append(f"  │ Semántico multi-nivel:                     {result['score_semantico_multinivel']*100:>5.1f}%       │")
    lines.append("  └────────────────────────────────────────────────┘")
    lines.append("")
    lines.append("  ┌─ ANÁLISIS DE TEXTO IA ─────────────────────────┐")
    ia = result["analisis_ia"]
    icolor = "\033[91m" if "IA" in ia["label"] else "\033[92m"
    lines.append(f"  │ Clasificación:    {icolor}{ia['label']}{_RESET}              │")
    lines.append(f"  │ Probabilidad IA:  {ia['score']*100:.1f}%                       │")
    lines.append(f"  │ Perplejidad:      {ia['perplexity']:<8}                     │")
    lines.append(f"  │ Burstiness:       {ia['burstiness']:<8}                     │")
    lines.append(f"  │ Repetitividad:    {ia['repetitiveness']:<8}                     │")
    lines.append(f"  │ Entropía:         {ia['entropy']:<8}                     │")
    lines.append("  └────────────────────────────────────────────────┘")
    lines.append("")
    if result["fragmentos_similares"]:
        lines.append("  Fragmentos similares encontrados:")
        lines.append("  " + "─" * 56)
        for i, frag in enumerate(result["fragmentos_similares"][:5], 1):
            lines.append(f"  {i}. [Similitud: {frag['score']*100:.1f}%]")
            lines.append(f"     Doc A: {frag['frag_doc1'][:90]}...")
            lines.append(f"     Doc B: {frag['frag_doc2'][:90]}...")
            lines.append("")
    lines.append("=" * 60)
    return "\n".join(lines)

def generate_html_report(result: dict) -> str:
    f = result["score_final"]
    if f > 0.75:
        nivel_color = "#dc3545"
    elif f > 0.45:
        nivel_color = "#ffc107"
    else:
        nivel_color = "#28a745"
    ia = result["analisis_ia"]
    icolor = "#dc3545" if "IA" in ia["label"] else "#28a745"
    frags = result["fragmentos_similares"][:5]
    frag_rows = ""
    for i, frag in enumerate(frags, 1):
        frag_rows += f"""
        <tr>
            <td>{i}</td>
            <td style="color:{'#dc3545' if frag['score'] > 0.85 else '#ffc107'}">{frag['score']*100:.1f}%</td>
            <td><em>{frag['frag_doc1'][:120]}...</em></td>
            <td><em>{frag['frag_doc2'][:120]}...</em></td>
        </tr>"""
    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<title>Informe Mini-Turnitin</title>
<style>
  body {{
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    max-width: 900px; margin: 30px auto; padding: 0 20px;
    background: #f5f7fa; color: #1a1a2e;
  }}
  .header {{
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    color: white; padding: 30px; border-radius: 12px; margin-bottom: 25px;
  }}
  .header h1 {{ margin: 0; font-size: 1.8em; }}
  .header p {{ margin: 5px 0 0; opacity: .85; }}
  .card {{
    background: white; border-radius: 10px; padding: 20px 25px;
    box-shadow: 0 2px 8px rgba(0,0,0,.08); margin-bottom: 20px;
  }}
  .card h2 {{ margin: 0 0 15px; font-size: 1.2em; color: #1a1a2e; }}
  .score-big {{
    font-size: 3em; font-weight: 700;
    text-align: center; margin: 10px 0;
  }}
  .level-badge {{
    display: inline-block; padding: 6px 16px; border-radius: 20px;
    font-weight: 600; font-size: .9em; color: white;
  }}
  .metric-row {{
    display: flex; justify-content: space-between; padding: 8px 0;
    border-bottom: 1px solid #eee;
  }}
  .metric-row:last-child {{ border-bottom: none; }}
  .metric-label {{ color: #666; }}
  .metric-value {{ font-weight: 600; }}
  table {{
    width: 100%; border-collapse: collapse; font-size: .9em;
  }}
  th {{ text-align: left; padding: 10px 8px; background: #f0f2f5; }}
  td {{ padding: 8px; border-bottom: 1px solid #eee; }}
  .bar-bg {{ background: #e9ecef; border-radius: 4px; height: 8px; overflow: hidden; }}
  .bar-fill {{ height: 8px; border-radius: 4px; }}
</style>
</head>
<body>
  <div class="header">
    <h1>📄 Informe Mini-Turnitin</h1>
    <p>Documento: {result.get('doc_name', 'N/A')} | Fecha: {datetime.now().strftime('%d/%m/%Y %H:%M')}</p>
  </div>

  <div class="card" style="text-align:center;">
    <h2>Resultado Global</h2>
    <div class="score-big" style="color:{nivel_color};">{f*100:.1f}%</div>
    <span class="level-badge" style="background:{nivel_color};">{result['nivel']}</span>
    <div class="bar-bg" style="margin-top:15px;">
      <div class="bar-fill" style="width:{f*100}%;background:{nivel_color};"></div>
    </div>
  </div>

  <div class="card">
    <h2>Desglose de Métricas</h2>
    <div class="metric-row">
      <span class="metric-label">Léxico (TF-IDF + CharNGram + MinHash)</span>
      <span class="metric-value">{result['score_lexico']*100:.1f}%</span>
    </div>
    <div class="metric-row">
      <span class="metric-label" style="padding-left:20px;">├ TF-IDF</span>
      <span class="metric-value">{result['score_tfidf']*100:.1f}%</span>
    </div>
    <div class="metric-row">
      <span class="metric-label" style="padding-left:20px;">└ MinHash</span>
      <span class="metric-value">{result['score_minhash']*100:.1f}%</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Semántico (Sentence-BERT)</span>
      <span class="metric-value">{result['score_semantico']*100:.1f}%</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Semántico multi-nivel</span>
      <span class="metric-value">{result['score_semantico_multinivel']*100:.1f}%</span>
    </div>
  </div>

  <div class="card">
    <h2>Análisis de Texto IA</h2>
    <div style="text-align:center;margin:10px 0;">
      <span class="level-badge" style="background:{icolor};">{ia['label']}</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Probabilidad IA</span>
      <span class="metric-value">{ia['score']*100:.1f}%</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Perplejidad</span>
      <span class="metric-value">{ia['perplexity']}</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Burstiness</span>
      <span class="metric-value">{ia['burstiness']}</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Repetitividad</span>
      <span class="metric-value">{ia['repetitiveness']}</span>
    </div>
    <div class="metric-row">
      <span class="metric-label">Entropía</span>
      <span class="metric-value">{ia['entropy']}</span>
    </div>
  </div>
  <div class="card">
    <h2>Fragmentos Similares</h2>
    <table>
      <tr><th>#</th><th>Similitud</th><th>Documento Alumno</th><th>Documento Corpus</th></tr>
      {frag_rows if frag_rows else '<tr><td colspan="4" style="text-align:center;color:#999;">No se encontraron fragmentos con alta similitud.</td></tr>'}
    </table>
  </div>
</body>
</html>"""
