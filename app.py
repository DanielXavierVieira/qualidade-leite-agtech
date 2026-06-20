"""
app.py
Dashboard interativo para classificação da qualidade do leite.
Utiliza Streamlit para interface web com modelo de Machine Learning.
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import numpy as np

# ── Configuração da página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Qualidade do Leite - ML Dashboard",
    page_icon="🥛",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CSS customizado para visual premium ─────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Tema geral */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Título principal */
    .main-title {
        font-family: 'Inter', sans-serif;
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-family: 'Inter', sans-serif;
        font-size: 1.05rem;
        color: #8b95a5;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Cards de métricas */
    .metric-card {
        background: linear-gradient(135deg, #1e1e2f 0%, #2d2d44 100%);
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid rgba(102, 126, 234, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.25);
    }

    .metric-value {
        font-family: 'Inter', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        color: #667eea;
    }

    .metric-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.85rem;
        color: #8b95a5;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* Resultado da predição */
    .result-box {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin-top: 1rem;
        animation: fadeIn 0.6s ease-in-out;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .result-high {
        background: linear-gradient(135deg, #00b09b, #96c93d);
        color: white;
    }

    .result-medium {
        background: linear-gradient(135deg, #f7971e, #ffd200);
        color: #1e1e2f;
    }

    .result-low {
        background: linear-gradient(135deg, #eb3349, #f45c43);
        color: white;
    }

    .result-emoji {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }

    .result-text {
        font-family: 'Inter', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
    }

    .result-desc {
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        margin-top: 0.5rem;
        opacity: 0.9;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }

    section[data-testid="stSidebar"] .stMarkdown h2 {
        color: #667eea;
    }

    /* Divisor */
    .divider {
        height: 3px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        border: none;
        margin: 2rem 0;
        border-radius: 2px;
    }

    /* Seção do gráfico */
    .chart-header {
        font-family: 'Inter', sans-serif;
        font-size: 1.3rem;
        font-weight: 600;
        color: #e0e0e0;
        margin-bottom: 1rem;
    }

    /* Nomes dos alunos */
    .alunos {
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        color: #8b95a5;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 400;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

# ── Título principal ────────────────────────────────────────────────────────
st.markdown('<div class="main-title">Classificação Inteligente da Qualidade do Leite 🥛</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Dashboard de Machine Learning para análise e predição da qualidade de amostras de leite</div>', unsafe_allow_html=True)
st.markdown('<div class="alunos">Alunos: Daniel Xavier ● Luiz Brasileiro</div>', unsafe_allow_html=True)

# ── Carregamento dos dados e modelos ────────────────────────────────────────
@st.cache_data
def carregar_dados():
    df = pd.read_csv('milknew.csv')
    df.columns = ['pH', 'Temperatura', 'Sabor', 'Odor', 'Gordura', 'Turbidez', 'Cor', 'Qualidade']
    return df

@st.cache_resource
def carregar_modelo():
    modelo = joblib.load('modelo_leite.pkl')
    scaler = joblib.load('scaler_leite.pkl')
    return modelo, scaler

df = carregar_dados()
modelo, scaler = carregar_modelo()

# ── Cards de métricas ───────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

total = len(df)
high_count = len(df[df['Qualidade'] == 'high'])
medium_count = len(df[df['Qualidade'] == 'medium'])
low_count = len(df[df['Qualidade'] == 'low'])

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{total}</div>
        <div class="metric-label">📊 Total de Amostras</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #96c93d;">{high_count}</div>
        <div class="metric-label">🟢 Qualidade Alta</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #ffd200;">{medium_count}</div>
        <div class="metric-label">🟡 Qualidade Média</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: #f45c43;">{low_count}</div>
        <div class="metric-label">🔴 Qualidade Baixa</div>
    </div>
    """, unsafe_allow_html=True)

# ── Divisor ─────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Gráfico Histórico ──────────────────────────────────────────────────────
st.markdown('<div class="chart-header">📈 Distribuição Histórica da Qualidade das Amostras</div>', unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#0e1117')
ax.set_facecolor('#0e1117')

palette = {'high': '#96c93d', 'medium': '#ffd200', 'low': '#f45c43'}
order = ['low', 'medium', 'high']

sns.countplot(
    data=df,
    x='Qualidade',
    palette=palette,
    order=order,
    ax=ax,
    edgecolor='white',
    linewidth=0.8
)

# Adicionar valores sobre as barras
for container in ax.containers:
    ax.bar_label(container, fmt='%d', fontsize=13, fontweight='bold', color='white', padding=5)

ax.set_xlabel('Qualidade', fontsize=13, color='#8b95a5', fontweight='500', labelpad=10)
ax.set_ylabel('Quantidade de Amostras', fontsize=13, color='#8b95a5', fontweight='500', labelpad=10)
ax.tick_params(colors='#8b95a5', labelsize=11)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_color('#2d2d44')
ax.spines['bottom'].set_color('#2d2d44')
ax.grid(axis='y', alpha=0.1, color='white')

plt.tight_layout()
st.pyplot(fig)

# ── Divisor ─────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

# ── Sidebar: Entrada de dados do usuário ────────────────────────────────────
st.sidebar.markdown("## 🧪 Análise de Novo Lote")
st.sidebar.markdown("---")
st.sidebar.markdown("### Parâmetros Físico-Químicos")

pH = st.sidebar.slider(
    "🔬 pH da Amostra",
    min_value=3.0,
    max_value=9.0,
    value=6.6,
    step=0.1,
    help="Nível de acidez/alcalinidade do leite. Valores ideais: 6.5 - 6.8"
)

temperatura = st.sidebar.slider(
    "🌡️ Temperatura (°C)",
    min_value=30,
    max_value=90,
    value=37,
    step=1,
    help="Temperatura da amostra no momento da análise"
)

cor = st.sidebar.slider(
    "🎨 Cor (Índice)",
    min_value=240,
    max_value=255,
    value=250,
    step=1,
    help="Índice de coloração da amostra (240-255)"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Indicadores Sensoriais")

sabor = st.sidebar.radio(
    "👅 Sabor",
    options=[0, 1],
    format_func=lambda x: "🟢 Característico" if x == 1 else "🔴 Alterado (Ácido)",
    horizontal=True,
    help="Avaliação sensorial do sabor"
)

odor = st.sidebar.radio(
    "👃 Odor",
    options=[0, 1],
    format_func=lambda x: "🟢 Normal" if x == 1 else "🔴 Forte/Anormal",
    horizontal=True,
    help="Avaliação sensorial do odor"
)

gordura = st.sidebar.radio(
    "🧈 Gordura",
    options=[0, 1],
    format_func=lambda x: "🟢 No Padrão" if x == 1 else "🔴 Fora do Padrão",
    horizontal=True,
    help="Teor de gordura dentro do padrão"
)

turbidez = st.sidebar.radio(
    "💧 Turbidez",
    options=[0, 1],
    format_func=lambda x: "🟢 Normal" if x == 1 else "🔴 Alta (Turvo)",
    horizontal=True,
    help="Nível de turbidez da amostra"
)

# ── Botão de Classificação ──────────────────────────────────────────────────
st.sidebar.markdown("---")
classificar = st.sidebar.button("🚀 Classificar Lote", use_container_width=True, type="primary")

# ── Resultado da Predição ───────────────────────────────────────────────────
st.markdown('<div id="resultado-scroll-anchor"></div>', unsafe_allow_html=True)
st.markdown('<div class="chart-header">🎯 Resultado da Classificação</div>', unsafe_allow_html=True)

if classificar:
    # ── Auto-scroll suave até o resultado ────────────────────────────────
    components.html("""
    <script>
        // Acessa a janela pai (Streamlit) e faz scroll suave até a âncora do resultado
        const scrollToResult = () => {
            const parentDoc = window.parent.document;
            const anchor = parentDoc.getElementById('resultado-scroll-anchor');
            if (anchor) {
                anchor.scrollIntoView({ behavior: 'smooth', block: 'start' });
            } else {
                // Fallback: scroll até o final da página
                parentDoc.querySelector('section.main').scrollTo({
                    top: parentDoc.querySelector('section.main').scrollHeight,
                    behavior: 'smooth'
                });
            }
        };
        // Delay para aguardar o Streamlit renderizar o conteúdo do resultado
        setTimeout(scrollToResult, 400);
    </script>
    """, height=0, scrolling=False)
    # Montar array com os dados de entrada
    dados_entrada = np.array([[pH, temperatura, sabor, odor, gordura, turbidez, cor]])

    # Aplicar normalização
    dados_normalizados = scaler.transform(dados_entrada)

    # Realizar predição
    resultado = modelo.predict(dados_normalizados)[0]

    # Exibir parâmetros informados
    st.markdown("##### 📋 Parâmetros Informados:")
    param_col1, param_col2, param_col3, param_col4 = st.columns(4)
    with param_col1:
        st.metric("pH", f"{pH}")
        st.metric("Sabor", "Característico" if sabor else "Alterado (Ácido)")
    with param_col2:
        st.metric("Temperatura", f"{temperatura}°C")
        st.metric("Odor", "Normal" if odor else "Forte/Anormal")
    with param_col3:
        st.metric("Cor", f"{cor}")
        st.metric("Gordura", "No Padrão" if gordura else "Fora do Padrão")
    with param_col4:
        st.metric("Turbidez", "Normal" if turbidez else "Alta (Turvo)")

    st.markdown("")

    # Exibir resultado com estilo
    if resultado == 'high':
        st.success("✅ **QUALIDADE ALTA** — O lote analisado atende todos os padrões de excelência!")
        st.markdown("""
        <div class="result-box result-high">
            <div class="result-emoji">🏆</div>
            <div class="result-text">Qualidade ALTA</div>
            <div class="result-desc">O lote de leite analisado apresenta excelente qualidade. Aprovado para comercialização premium.</div>
        </div>
        """, unsafe_allow_html=True)

    elif resultado == 'medium':
        st.info("ℹ️ **QUALIDADE MÉDIA** — O lote atende os padrões mínimos, mas pode ser melhorado.")
        st.markdown("""
        <div class="result-box result-medium">
            <div class="result-emoji">⚠️</div>
            <div class="result-text">Qualidade MÉDIA</div>
            <div class="result-desc">O lote de leite apresenta qualidade aceitável. Recomenda-se revisão dos processos de produção.</div>
        </div>
        """, unsafe_allow_html=True)

    elif resultado == 'low':
        st.error("❌ **QUALIDADE BAIXA** — O lote NÃO atende os padrões mínimos de qualidade!")
        st.markdown("""
        <div class="result-box result-low">
            <div class="result-emoji">🚫</div>
            <div class="result-text">Qualidade BAIXA</div>
            <div class="result-desc">O lote de leite apresenta qualidade insatisfatória. Não recomendado para comercialização.</div>
        </div>
        """, unsafe_allow_html=True)

else:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #1e1e2f 0%, #2d2d44 100%);
        border-radius: 16px;
        padding: 3rem;
        text-align: center;
        border: 1px dashed rgba(102, 126, 234, 0.3);
    ">
        <div style="font-size: 3rem; margin-bottom: 1rem;">🧪</div>
        <div style="font-family: 'Inter', sans-serif; font-size: 1.1rem; color: #8b95a5;">
            Configure os parâmetros na barra lateral e clique em <strong style="color: #667eea;">Classificar Lote</strong> para obter a predição.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #4a4a6a; font-size: 0.8rem; font-family: 'Inter', sans-serif; padding: 1rem 0;">
    🥛 Dashboard de Qualidade do Leite &nbsp;|&nbsp; Modelo: Logistic Regression &nbsp;|&nbsp; Normalização: StandardScaler
</div>
""", unsafe_allow_html=True)
