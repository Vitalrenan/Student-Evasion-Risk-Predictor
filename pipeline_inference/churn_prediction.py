import pandas as pd
import streamlit as st
import pickle

def inference_pipeline(input_data):
    # Load the model
    try:
        with open('model/modelo_churn.pkl', 'rb') as file:
            model = pickle.load(file)
    except FileNotFoundError:
        st.error("Serviço de retenção indisponível.")
        model = None

    try:
        cols_seq = ['idade', 'semestre', 'matricula_tardia', 'percentual_bolsa',
        'freq_aulas', 'disc_grades', 'reprovacoes', 'tempo_liq_estudo',
        'ava_acessos_aprend', 'ava_acessos_secret', 'ava_acessos_exerc',
        'tutoria_attempts', 'tutoria_success', 'tutoria_sentimento',
        'pagamento_em_dia', 'divida_aging', 'enem_mat', 'enem_red', 'enem_ling',
        'enem_hum', 'enem_nat', 'genero_Feminino', 'genero_Masculino',
        'genero_Outro', 'state_AC', 'state_AL', 'state_AM', 'state_AP',
        'state_BA', 'state_CE', 'state_DF', 'state_ES', 'state_GO', 'state_MA',
        'state_MG', 'state_MS', 'state_MT', 'state_PA', 'state_PB', 'state_PE',
        'state_PI', 'state_PR', 'state_RJ', 'state_RN', 'state_RO', 'state_RR',
        'state_RS', 'state_SC', 'state_SE', 'state_SP', 'state_TO',
        'city_Aracaju', 'city_Belo Horizonte', 'city_Belém', 'city_Boa Vista',
        'city_Brasília', 'city_Campinas', 'city_Campo Grande', 'city_Cuiabá',
        'city_Curitiba', 'city_Feira de Santana', 'city_Florianópolis',
        'city_Fortaleza', 'city_Goiânia', 'city_Guarulhos', 'city_João Pessoa',
        'city_Macapá', 'city_Maceió', 'city_Manaus', 'city_Natal',
        'city_Niterói', 'city_Palmas', 'city_Porto Alegre', 'city_Porto Velho',
        'city_Recife', 'city_Rio Branco', 'city_Rio de Janeiro',
        'city_Salvador', 'city_Santos', 'city_São Luís', 'city_São Paulo',
        'city_Teresina', 'city_Uberlândia', 'city_Vitória', 'modalidade_EAD',
        'modalidade_Presencial', 'curso_Administração',
        'curso_Ciência da Computação', 'curso_Direito', 'curso_Enfermagem',
        'curso_Engenharia Civil', 'curso_Pedagogia', 'curso_Psicologia']
        input_data = input_data[cols_seq]
        api_call_churn_inference = model.predict_proba(input_data)
    except Exception as e:
       st.error(f"Erro ao fazer a predição")
       api_call_churn_inference = None


    sorted_thresholds=[0.294,0.48,0.694]
    if api_call_churn_inference[0][1] < sorted_thresholds[0]:
        churn_cls = "baixissimo_risco"
    else:
        if api_call_churn_inference[0][1] <= sorted_thresholds[1]:
            churn_cls = "baixo_risco"
        else:
            if api_call_churn_inference[0][1] <= sorted_thresholds[2]:
                churn_cls = "medio_risco"
            else:
                churn_cls = "alto_risco"

    return api_call_churn_inference[0][1],churn_cls