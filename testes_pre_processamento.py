import pandas as pd
import numpy as np
import random

class DataProcessor:
    def __init__(self, caminho_arquivo):
        self.caminho_arquivo = caminho_arquivo
        self.df = self.verificar_arquivo_corrompido()
    
    # Função para verificar se o arquivo CSV está corrompido
    def verificar_arquivo_corrompido(self):
        try:
            df = pd.read_csv(self.caminho_arquivo)
            if df.empty:
                raise pd.errors.EmptyDataError
            print("\nO arquivo foi carregado com sucesso. Não está corrompido.")
            return df
        
        except pd.errors.EmptyDataError:
            print("\nErro: O arquivo está vazio ou corrompido.")
        
        except pd.errors.ParserError:
            print("\nErro: O arquivo contém linhas corrompidas ou mal formatadas.")
        
        except FileNotFoundError:
            print("\nErro: O arquivo não foi encontrado.")
        
        except Exception as e:
            print(f"\nOcorreu um erro inesperado: {e}")
        
        return None
    
    # Função para verificar e tratar valores faltantes
    def tratar_valores_faltantes(self):
        if self.df.isnull().values.any():
            print("\nValores faltantes encontrados nas seguintes colunas:")
            print(self.df.isnull().sum()[self.df.isnull().sum() > 0])
            
            escolha = input("\nComo você deseja tratar os valores faltantes?\n"
                            "1. Remover linhas\n"
                            "2. Remover colunas\n"
                            "3. Preencher com a média\n"
                            "Escolha uma opção (1, 2 ou 3): ")
            
            if escolha == '1':
                self.df = self.df.dropna(axis=0)
                print("\nLinhas com valores faltantes foram removidas.")
            
            elif escolha == '2':
                self.df = self.df.dropna(axis=1)
                print("\nColunas com valores faltantes foram removidas.")
            
            elif escolha == '3':
                self.df = self.df.fillna(self.df.mean())
                print("\nValores nulos foram preenchidos com a média das colunas numéricas.")
            
            else:
                print("\nOpção inválida. Nenhuma alteração foi feita.")
        else:
            print("\nNenhum valor faltante foi encontrado no dataset.")
        
        return self.df

    # Função para remover outliers
    def remover_outliers(self):
        num_cols = self.df.select_dtypes(include=['float64', 'int64']).columns
        for col in num_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            limite_inferior = Q1 - 1.5 * IQR
            limite_superior = Q3 + 1.5 * IQR
            self.df = self.df[(self.df[col] >= limite_inferior) & (self.df[col] <= limite_superior)]
        
        print("Valores discrepantes removidos!")
        return self.df
    
    # Função para identificar e tratar valores incorretos
    def tratar_valores_incorretos(self):
        print("\nVerificando valores incorretos...")
        for coluna in self.df.columns:
            if self.df[coluna].dtype == 'object':
                incorretos = self.df[coluna].str.contains('erro', case=False, na=False)
                if incorretos.any():
                    print(f"\nValores incorretos encontrados na coluna '{coluna}':")
                    print(self.df[coluna][incorretos])
                    valor_frequente = self.df[coluna].mode()[0]
                    self.df.loc[incorretos, coluna] = valor_frequente
                    print(f"Valores incorretos na coluna '{coluna}' foram substituídos pelo valor '{valor_frequente}'.")
            
            elif np.issubdtype(self.df[coluna].dtype, np.number):
                incorretos = (self.df[coluna] < 0) | (self.df[coluna] > self.df[coluna].quantile(0.99) * 10)
                if incorretos.any():
                    print(f"\nValores incorretos encontrados na coluna '{coluna}':")
                    print(self.df[coluna][incorretos])
                    self.df[coluna] = np.where(incorretos, np.nan, self.df[coluna])
                    self.df[coluna] = self.df[coluna].fillna(self.df[coluna].mean())
                    print(f"Valores incorretos na coluna '{coluna}' foram substituídos pela média.")
    
    # Função para forçar a inserção de valores incorretos e um outlier 
    def inserir_dados_incorretos(self):
        num_modificacoes = 5  
    
        for _ in range(num_modificacoes):
            coluna = random.choice(self.df.columns)
            indice = random.randint(0, len(self.df) - 1)
            erro = random.choice(['NaN', 'valor_incorreto', 'outlier'])
            
            if erro == 'NaN':
                self.df.at[indice, coluna] = np.nan
                print(f"Inserido NaN em: [Linha {indice}, Coluna '{coluna}']")
            
            elif erro == 'valor_incorreto':
                if np.issubdtype(self.df[coluna].dtype, np.number):
                    self.df.at[indice, coluna] = -99999
                else:
                    self.df.at[indice, coluna] = 'valor_errado'
                print(f"Inserido valor incorreto em: [Linha {indice}, Coluna '{coluna}']")
            
            elif erro == 'outlier':
                if np.issubdtype(self.df[coluna].dtype, np.number):
                    self.df.at[indice, coluna] = self.df[coluna].mean() * 100
                    print(f"Inserido outlier em: [Linha {indice}, Coluna '{coluna}']")
        
        return self.df
    
    def processar_dados(self):
        if self.df is not None:
            print("\nIniciando o pré-processamento...")
            
            self.inserir_dados_incorretos()
            self.tratar_valores_faltantes()
            self.tratar_valores_incorretos()
            self.remover_outliers()            
            self.df.to_csv('dados_processados.csv', index=False)
            print("\nPré-processamento concluído. Arquivo salvo como 'dados_processados.csv'.")


def main():
    caminho_arquivo = input("Digite o nome do arquivo CSV: ")
    processor = DataProcessor(caminho_arquivo)
    processor.processar_dados()

main()
