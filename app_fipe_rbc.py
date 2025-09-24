import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics.pairwise import euclidean_distances
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Sistema FIPE - RBC Multivariado",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Seção 1: Carregamento e Pré-processamento dos Dados ---
@st.cache_data
def load_fipe_data():
    try:
        df = pd.read_csv('fipe_cars.csv')
        df = df.dropna(subset=['brand', 'model', 'fuel', 'gear', 'year_model', 'avg_price_brl'])
        df = df[(df['avg_price_brl'] >= 5000) & (df['avg_price_brl'] <= 2000000)]
        df = df[df['year_model'] >= 2000]
        df['engine_numeric'] = df['engine_size'].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)

        # Codificação de categóricos
        le_fuel, le_gear = LabelEncoder(), LabelEncoder()
        df['fuel_encoded'] = le_fuel.fit_transform(df['fuel'])
        df['gear_encoded'] = le_gear.fit_transform(df['gear'])

        return df, le_fuel, le_gear
    except FileNotFoundError:
        st.error("Arquivo 'fipe_cars.csv' não encontrado!")
        st.stop()
    except Exception as e:
        st.error(f"Erro ao carregar dados: {str(e)}")
        st.stop()

with st.spinner("Carregando dados FIPE..."):
    df, le_fuel, le_gear = load_fipe_data()

# --- Seção 2: Interface Principal ---
st.title("Sistema FIPE - Raciocínio Baseado em Casos (RBC)")
st.subheader("Busca Multivariada de Carros por Similaridade")

with st.form("price_analysis_form"):
    st.markdown("#### Defina seu Orçamento")
    col_price1, col_price2 = st.columns([3, 2])

    with col_price1:
        target_price = st.text_input(
            "Quanto você pretende gastar? (R$)",
            value="50000",
            placeholder="Ex: 45000, 120000, 80000",
            help="Digite apenas números, sem pontos ou vírgulas"
        )
        try:
            target_price = float(target_price.replace(",", "").replace(".", ""))
            if target_price < 5000:
                target_price = 5000
            elif target_price > 2000000:
                target_price = 2000000
        except:
            target_price = 50000

    with col_price2:
        price_tolerance = st.selectbox(
            "Flexibilidade no preço",
            options=[10, 15, 20, 25, 30],
            index=2,
            format_func=lambda x: f"± {x}%",
            help="O quanto você aceita pagar a mais ou a menos"
        )

    st.markdown("---")
    st.markdown("#### Filtros Opcionais *(deixe 'Qualquer' se não tiver preferência)*")

    col1, col2, col3 = st.columns(3)
    with col1:
        fuel_options = ['Qualquer'] + sorted(df['fuel'].unique())
        selected_fuel = st.selectbox("Combustível", options=fuel_options)
    with col2:
        gear_options = ['Qualquer'] + sorted(df['gear'].unique())
        selected_gear = st.selectbox("Câmbio", options=gear_options)
    with col3:
        max_results = st.selectbox("Quantos resultados?", options=[10, 15, 20, 30], index=1)

    st.markdown("---")
    search_button = st.form_submit_button("ENCONTRAR MEUS CARROS", use_container_width=True, type="primary")

if search_button:
    # --- Criação do caso-alvo (novo problema) ---
    case = {
        "avg_price_brl": target_price,
        "year_model": df['year_model'].median(),
        "engine_numeric": df['engine_numeric'].median(),
        "fuel_encoded": le_fuel.transform([selected_fuel])[0] if selected_fuel != 'Qualquer' else df['fuel_encoded'].median(),
        "gear_encoded": le_gear.transform([selected_gear])[0] if selected_gear != 'Qualquer' else df['gear_encoded'].median()
    }

    # --- Seleção de features para comparação ---
    features = ["avg_price_brl", "year_model", "engine_numeric", "fuel_encoded", "gear_encoded"]

    # Normalização dos dados
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df[features])
    case_scaled = scaler.transform(pd.DataFrame([case]))

    # Cálculo da distância euclidiana
    distances = euclidean_distances(case_scaled, df_scaled)[0]
    df['similarity'] = 1 / (1 + distances)  # maior = mais parecido

    # Ordena por similaridade
    top_results = df.sort_values("similarity", ascending=False).head(max_results)

    st.subheader(f"Top {len(top_results)} Carros Mais Similares")

    for idx, (_, car) in enumerate(top_results.iterrows(), 1):
        with st.expander(f"#{idx} {car['brand']} {car['model']} ({int(car['year_model'])}) - R$ {car['avg_price_brl']:,.0f}", expanded=(idx <= 3)):
            col1, col2 = st.columns([3, 2])
            with col1:
                st.markdown(f"""
                **Marca:** {car['brand']}  
                **Modelo:** {car['model']}  
                **Ano:** {int(car['year_model'])}  
                **Combustível:** {car['fuel']}  
                **Câmbio:** {car['gear']}  
                """)
            with col2:
                st.metric(
                    "Preço Médio",
                    f"R$ {car['avg_price_brl']:,.0f}"
                )
                st.info(f"Similaridade: {car['similarity']:.2f}")
