import pandas as pd

# Carregar o arquivo CSV
#df = pd.read_csv('testes.csv')

# Filtrar os dados com base nos valores da coluna 'label'
#valores_desejados = ['BenignTraffic', 'Mirai-greip_flood', 'Mirai-udpplain', 'Mirai-greeth_flood']
#df_filtrado = df[df['label'].isin(valores_desejados)]

# Exibir o resultado filtrado
#print(df_filtrado)

# Opcional: Salvar o resultado filtrado em um novo arquivo CSV
#df_filtrado.to_csv('resultado_filtrado.csv', index=False)

import pandas as pd

# Lê o arquivo CSV original
df = pd.read_csv('dados_concatenados.csv')

# Calcula 10% da quantidade total de linhas
tamanho = int(len(df) * 0.5)

# Seleciona os primeiros 10% das linhas
df_reduzido = df.head(tamanho)

# Salva o novo arquivo CSV com 10% dos dados
df_reduzido.to_csv('novo_arquivo.csv', index=False)

print("Arquivo salvo com 10 dos dados.")
