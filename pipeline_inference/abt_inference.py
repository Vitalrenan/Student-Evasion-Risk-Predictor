import pandas as pd

def abt_pipeline(input_data):
    input_data = pd.DataFrame(input_data)

    input_data['genero'] = pd.Categorical(input_data['genero'], categories=['Masculino', 'Feminino', 'Outro'])
    input_data['state'] = pd.Categorical(input_data['state'], categories=['SC', 'MA', 'AL', 'MG', 'MS', 'DF', 'SP', 'MT', 'PB', 'SE', 'RS','PR', 'RN', 'BA', 'TO', 'AM', 'AP', 'PI', 'ES', 'PE', 'RJ', 'RR','AC', 'GO', 'CE', 'RO', 'PA'])
    input_data['city'] = pd.Categorical(input_data['city'], categories=['Florianópolis', 'São Luís', 'Maceió', 'Uberlândia','Campo Grande', 'Brasília', 'São Paulo', 'Cuiabá', 'João Pessoa','Aracaju', 'Porto Alegre', 'Curitiba', 'Natal', 'Feira de Santana', 'Palmas', 'Manaus', 'Macapá', 'Teresina', 'Guarulhos', 'Vitória','Recife', 'Rio de Janeiro', 'Boa Vista', 'Belo Horizonte','Rio Branco', 'Salvador', 'Goiânia', 'Fortaleza', 'Niterói','Porto Velho', 'Santos', 'Campinas', 'Belém'])
    input_data['modalidade'] = pd.Categorical(input_data['modalidade'], categories=['Presencial', 'EAD'])
    input_data['curso'] = pd.Categorical(input_data['curso'], categories=['Pedagogia', 'Ciência da Computação', 'Psicologia','Engenharia Civil', 'Administração', 'Direito', 'Enfermagem'])

    input_data_processed = pd.get_dummies(input_data, columns=['genero', 'state', 'city', 'modalidade', 'curso'])

    #categorical_cols = input_data.select_dtypes(include=['object', 'category']).columns
    #input_data_processed = pd.get_dummies(input_data, columns=categorical_cols, drop_first=True)
    return input_data_processed

