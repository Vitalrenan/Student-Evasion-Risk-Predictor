import streamlit as st
import pandas as pd
from pipeline_inference.abt_inference import abt_pipeline
from pipeline_inference.churn_prediction import inference_pipeline
from pipeline_inference.explicability import explicability_with_shap
from pipeline_inference.llm_recomendation import openai_inference



# --- Page Configuration ---
# This should be the first Streamlit command in your app
st.set_page_config(
    page_title="Student Churn Prediction",
    page_icon="🎓",
    layout="wide",
)

# --- Sidebar Header ---
st.sidebar.header("Input Features")

# --- Input Fields ---

# Demographics
st.sidebar.subheader("👤 Demographic Information")
idade = st.sidebar.slider("Idade (Age)", 16, 70, 25)
genero = st.sidebar.selectbox("Gênero (Gender)", ["Masculino", "Feminino", "Outro"])
state = st.sidebar.text_input("State (e.g., SP, RJ, MG)", "SP")
city = st.sidebar.text_input("City", "São Paulo")

# ---
st.sidebar.divider()
# ---

# Academic Information
st.sidebar.subheader("📚 Academic Information")
modalidade = st.sidebar.selectbox("Modalidade (Modality)", ["Presencial", "Online"])
curso = st.sidebar.selectbox(
    "Curso (Course)",
    [
        "Pedagogia", "Ciência da Computação", "Psicologia", "Engenharia Civil",
        "Administração", "Enfermagem", "Direito", "Medicina"
    ],
)
semestre = st.sidebar.slider("Semestre (Semester)", 1, 12, 5)
matricula_tardia = st.sidebar.radio("Matrícula Tardia (Late Enrollment)", [-1, 0, 1], index=1, format_func=lambda x: {-1: "Not Applicable", 0: "No", 1: "Yes"}[x])
percentual_bolsa = st.sidebar.slider("Percentual de Bolsa (Scholarship Percentage)", 0, 100, 25)
freq_aulas = st.sidebar.slider("Frequência às Aulas (Class Attendance %)", 0.0, 1.0, 0.75, format="%.2f")
disc_grades = st.sidebar.slider("Média Geral (Overall Average Grade)", 0.0, 10.0, 7.5)
reprovacoes = st.sidebar.number_input("Nº de Reprovações (Number of Failures)", min_value=0, max_value=10, step=1, value=0)
# MODIFIED: Changed arguments to floats to match Dtype float64
tempo_liq_estudo = st.sidebar.slider("Tempo Líquido de Estudo (Weekly Study Hours)", 0.0, 50.0, 10.0, step=0.5)

# ---
st.sidebar.divider()
# ---

# Student Engagement
st.sidebar.subheader("🧑‍💻 Student Engagement")
ava_acessos_aprend = st.sidebar.number_input("Acessos AVA - Aprendizagem (LMS Access - Learning)", min_value=0, value=50)
ava_acessos_secret = st.sidebar.number_input("Acessos AVA - Secretaria (LMS Access - Admin)", min_value=0, value=10)
ava_acessos_exerc = st.sidebar.number_input("Acessos AVA - Exercícios (LMS Access - Exercises)", min_value=0, value=30)
tutoria_attempts = st.sidebar.number_input("Tentativas de Contato Tutoria (Tutoring Contact Attempts)", min_value=0, value=3)
tutoria_success = st.sidebar.number_input("Contatos com Sucesso Tutoria (Successful Tutoring Contacts)", min_value=0, value=2)
# MODIFIED: Changed from selectbox to slider to match Dtype float64
tutoria_sentimento = st.sidebar.slider("Sentimento Tutoria (Tutoring Sentiment)", -1.0, 1.0, 0.0, help="-1.0: Negative, 0.0: Neutral, 1.0: Positive")

# ---
st.sidebar.divider()
# ---

# Financial Information
st.sidebar.subheader("💵 Financial Information")
pagamento_em_dia = st.sidebar.radio("Pagamento em Dia (Payments Up to Date)", [1, 0], format_func=lambda x: {1: "Yes", 0: "No"}[x])
divida_aging = st.sidebar.slider("Dívida Aging (Debt Aging in days)", 0, 365, 0)


# ---
st.sidebar.divider()
# ---

# ENEM Scores
st.sidebar.subheader("📝 ENEM Scores")
enem_mat = st.sidebar.slider("ENEM - Matemática (Math)", 0.0, 1000.0, 500.0)
enem_red = st.sidebar.slider("ENEM - Redação (Writing)", 0.0, 1000.0, 500.0)
enem_ling = st.sidebar.slider("ENEM - Linguagens (Languages)", 0.0, 1000.0, 500.0)
enem_hum = st.sidebar.slider("ENEM - Ciências Humanas (Humanities)", 0.0, 1000.0, 500.0)
enem_nat = st.sidebar.slider("ENEM - Ciências da Natureza (Natural Sciences)", 0.0, 1000.0, 500.0)


# --- Main Page Content ---

st.title("🎓 Student Churn Prediction")
st.markdown("Use the sidebar to input the student's data and see the model's prediction.")
st.divider()

# --- Visual Display of Inputs ---

st.subheader("📊 Input Data Summary")

# Create a dictionary to hold the input data for the prediction pipeline
input_data = {
    "idade": [idade],
    "genero": [genero],
    "state": [state],
    "city": [city],
    "modalidade": [modalidade],
    "curso": [curso],
    "semestre": [semestre],
    "matricula_tardia": [matricula_tardia],
    "percentual_bolsa": [percentual_bolsa],
    "freq_aulas": [freq_aulas],
    "disc_grades": [disc_grades],
    "reprovacoes": [reprovacoes],
    "tempo_liq_estudo": [tempo_liq_estudo],
    "ava_acessos_aprend": [ava_acessos_aprend],
    "ava_acessos_secret": [ava_acessos_secret],
    "ava_acessos_exerc": [ava_acessos_exerc],
    "tutoria_attempts": [tutoria_attempts],
    "tutoria_success": [tutoria_success],
    "tutoria_sentimento": [tutoria_sentimento],
    "pagamento_em_dia": [pagamento_em_dia],
    "divida_aging": [divida_aging],
    "enem_mat": [enem_mat],
    "enem_red": [enem_red],
    "enem_ling": [enem_ling],
    "enem_hum": [enem_hum],
    "enem_nat": [enem_nat]
}

# Use columns to create a dashboard layout
col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.markdown("##### 👤 Student Profile")
        st.metric(label="Idade (Age)", value=f"{idade} anos")
        st.text(f"Gênero: {genero}")
        st.text(f"Local: {city}, {state}")
        st.text(f"Curso: {curso}")

with col2:
    with st.container(border=True):
        st.markdown("##### 📚 Academic")
        st.metric(label="Média Geral", value=f"{disc_grades:.1f}")
        st.metric(label="Frequência às Aulas", value=f"{freq_aulas:.0%}")
        st.metric(label="Nº de Reprovações", value=f"{reprovacoes}")

with col3:
    with st.container(border=True):
        st.markdown("##### 💵 Financial")
        st.metric(label="Percentual de Bolsa", value=f"{percentual_bolsa}%")
        st.metric(label="Dívida (Aging)", value=f"{divida_aging} dias")
        pag_status_text = "Em dia" if pagamento_em_dia == 1 else "Em atraso"
        st.text(f"Pagamentos: {pag_status_text}")

st.divider()

# --- Prediction Section ---

# Layout for the button and the results
pred_col1, pred_col2 = st.columns([1, 2]) # Right side is twice as wide


if st.button("Calcular Score de Evasão", type="primary", use_container_width=True):

    with pred_col1:
        with st.spinner("Analyzing student profile and running prediction..."):
            # 1. Pre-process the input data
            input_data_processed = abt_pipeline(input_data) 
            #st.dataframe(input_data_processed)
            #input_data_processed.to_csv('teste.csv',index=False)

            # 2. Make a prediction
            #st.markdown(input_data_processed.info())
            inference_results = inference_pipeline(input_data_processed)

            # 3. Display the results
            churn_probability, risk_class = inference_results

            #st.markdown(inference_results)
            st.subheader("Prediction Results")

            # # Determine the color for the delta based on risk
            delta_color = "inverse" if risk_class == "alto_risco" else "normal"
            #st.markdown(churn_probability)
            st.metric(
                label="Churn Risk Score",
                value=f"{churn_probability:.1%}",
                help="This is the model's predicted probability that the student will churn.",
                delta=f"{risk_class} Risk",
                delta_color=delta_color
            )
            
            if risk_class == "alto_risco":
                st.error("Recomendação de ação: This student is at a high risk of churning. Consider intervention strategies.", icon="🚨")
            else:
                st.success(f"{risk_class}: O Aluno não apresenta risco iminente de evasão.", icon="✅")


    with pred_col2:
        st.subheader("Churn Prediction and Explanation")
        shap_values_for_plot, shap_plot, top_features_df  = explicability_with_shap(input_data_processed)
    
    st.subheader("Explanation of Key Factors Influencing Churn Prediction")
    st.dataframe(top_features_df)
    with st.spinner("Explicabilidade com linguagem natural"):
        with open('dicionario_variaveis.txt', 'r') as file:
            dict_str = file.read()
            
        explainability_prompt=f"""
        system: You are must analyze the student's reasons for his university dropout.
        Your job is to analyze the churn prediction and the SHAP values to provide a clear and concise
        explanation of the main factors contributing to the student's risk of dropout.
        ---
        Shap Data:{top_features_df}
        ----
        Student's churn prediction: {churn_probability}. 
        Churn class: {risk_class}.
        ----
        variable dictionary:{dict_str}.
        ----
        Output: Provide a detailed explanation in Portuguese of the top factors influencing this prediction.
        """
        nlp_expicability = openai_inference(explainability_prompt)
        st.subheader("Explanation of Key Factors Influencing Churn Prediction")
        st.markdown(nlp_expicability)