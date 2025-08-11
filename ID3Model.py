import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import (
    precision_recall_fscore_support, accuracy_score, 
    precision_score, recall_score, f1_score, classification_report, confusion_matrix
)

class ID3Model:
    def __init__(self, caminho_arquivo: str):
        self.caminho_arquivo = caminho_arquivo
        self.dados = None
        self.le = LabelEncoder()
        self.X = None
        self.y = None
        self.rotulos_originais = None

    def carregar_dados(self):
        self.dados = pd.read_csv(self.caminho_arquivo)
        self.dados['label'] = self.le.fit_transform(self.dados['label'])
        self.X = self.dados.drop(columns=['label'])
        self.y = self.dados['label']

    def mostrar_distribuicao_classes(self):
        self.rotulos_originais = self.le.inverse_transform(self.y.value_counts().index)
        contagens_originais = self.y.value_counts().tolist()
        print("Distribuicao das classes antes do balanceamento:")
        for rotulo, contagem in zip(self.rotulos_originais, contagens_originais):
            print(f"{rotulo}: {contagem}")

    def dividir_dados(self):
        X_treino, X_temp, y_treino, y_temp = train_test_split(
            self.X, self.y, test_size=0.3, random_state=0
        )
        X_val, X_teste, y_val, y_teste = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=0
        )
        return X_treino, X_val, X_teste, y_treino, y_val, y_teste

    def treinar_modelo(self, X_treino, y_treino, X_teste, y_teste, balanceador=None):
        modelo = DecisionTreeClassifier(criterion='entropy', random_state=42)  # Algoritmo ID3
        
        if balanceador:
            X_treino, y_treino = balanceador.fit_resample(X_treino, y_treino)
        
        modelo.fit(X_treino, y_treino)
        previsoes = modelo.predict(X_teste)
        
        prec, rec, f1, _ = precision_recall_fscore_support(y_teste, previsoes, average=None)
        print(f"\nResultados {'(Com ' + balanceador.__class__.__name__ + ')' if balanceador else '(Sem balanceamento)'}:")
        for classe, p, r, f in zip(self.rotulos_originais, prec, rec, f1):
            print(f"{classe}: Precision: {p:.9f}, Recall: {r:.9f}, F1-Score: {f:.9f}")
        
        return modelo

    def treinar_modelo_final(self, X_treino, y_treino, X_val, X_teste, y_val, y_teste, colunas_relevantes):
        #modelo_final = DecisionTreeClassifier(criterion='entropy', max_depth=10, random_state=62)  # ID3 com restrições de profundidade
        modelo_final = DecisionTreeClassifier( max_depth=10, max_features = None, min_samples_leaf = 1, min_samples_split = 5)
        modelo_final.fit(X_treino[colunas_relevantes], y_treino)

        for nome_conjunto, X, y in [('Treinamento', X_treino, y_treino), ('Validação', X_val, y_val), ('Teste', X_teste, y_teste)]:
            previsoes = modelo_final.predict(X[colunas_relevantes])
            self.imprimir_metricas(nome_conjunto, y, previsoes)

    def imprimir_metricas(self, nome_conjunto, y_real, previsoes):
        acuracia = accuracy_score(y_real, previsoes)
        precisao = precision_score(y_real, previsoes, average='weighted')
        recall = recall_score(y_real, previsoes, average='weighted')
        f1 = f1_score(y_real, previsoes, average='weighted')

        print(f"\nAcuracia ({nome_conjunto}): {acuracia:.9f}")
        print(f"Precisao ({nome_conjunto}): {precisao:.9f}")
        print(f"Recall ({nome_conjunto}): {recall:.9f}")
        print(f"F1 Pontos ({nome_conjunto}): {f1:.9f}")

        print(f"\nRelatorio de Classificacao ({nome_conjunto}):")
        report = classification_report(y_real, previsoes, target_names=self.rotulos_originais, digits=9)
        print(report)

         # Adicionar matriz de confusão
        matriz_confusao = confusion_matrix(y_real, previsoes)
        plt.figure(figsize=(8, 6))
        sns.heatmap(matriz_confusao, annot=True, fmt="d", cmap="Blues", xticklabels=self.rotulos_originais, yticklabels=self.rotulos_originais)
        plt.title(f'Matriz de Confusão ({nome_conjunto})')
        plt.xlabel('Previsão')
        plt.ylabel('Verdadeiro')
        plt.show()

    def selecionar_features_importantes(self):
        modelo_temporario = DecisionTreeClassifier(criterion='entropy', random_state=42)
        modelo_temporario.fit(self.X, self.y)
        importancias = modelo_temporario.feature_importances_
        importancias_df = pd.DataFrame({'Feature': self.X.columns, 'Importancia': importancias})
        return importancias_df[importancias_df['Importancia'] > 0]['Feature'].tolist()

    def plotar_curva_aprendizado(self, modelo):
        X_treino, X_teste, y_treino, y_teste = train_test_split(self.X, self.y, test_size=0.15, random_state=42)
        X_treino, X_valid, y_treino, y_valid = train_test_split(X_treino, y_treino, test_size=0.15, random_state=42)

        train_sizes, train_scores, test_scores = learning_curve(modelo, X_treino, y_treino, cv=5, scoring='accuracy', n_jobs=-1)

        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)

        valid_scores = []
        for size in train_sizes:
            modelo.fit(X_treino[:size], y_treino[:size])
            valid_scores.append(modelo.score(X_valid, y_valid))
        valid_scores = np.array(valid_scores)

        valid_mean = valid_scores
        valid_std = np.std(valid_scores)

        print("Resultados de Validação Cruzada (5 dobras):")
        print(f"Tamanho do Conjunto de Treinamento: {train_sizes}")
        print(f"Média Acurácia Treino: {train_mean}")
        print(f"Desvio Padrão Acurácia Treino: {train_std}")
        print(f"Média Acurácia Teste: {test_mean}")
        print(f"Desvio Padrão Acurácia Teste: {test_std}")
        print(f"Média Acurácia Validação: {valid_mean}")
        print(f"Desvio Padrão Acurácia Validação: {valid_std}")

        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', label='Acurácia Treino', color='blue')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')
        plt.plot(train_sizes, test_mean, 'o-', label='Acurácia Teste', color='green')
        plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2, color='green')
        plt.plot(train_sizes, valid_mean, 'o-', label='Acurácia Validação', color='orange')
        plt.fill_between(train_sizes, valid_mean - valid_std, valid_mean + valid_std, alpha=0.2, color='orange')

        plt.xlabel('Tamanho do Conjunto de Treinamento')
        plt.ylabel('Acurácia')
        plt.title('Curva de Aprendizado com Treino, Teste e Validação (5 dobras)')
        plt.legend(loc='best')
        plt.grid()
        plt.show()

    def executar(self):
        self.carregar_dados()
        self.mostrar_distribuicao_classes()
        
        X_treino, X_val, X_teste, y_treino, y_val, y_teste = self.dividir_dados()
        
        balanceadores = [None, RandomOverSampler(random_state=0)]
        #for balanceador in balanceadores:
           # self.treinar_modelo(X_treino, y_treino, X_teste, y_teste, balanceador)
        
        sampler = RandomOverSampler(random_state=0)
        X_treino_resampled, y_treino_resampled = sampler.fit_resample(X_treino, y_treino)
        colunas_relevantes = self.selecionar_features_importantes()

        self.treinar_modelo_final(X_treino_resampled, y_treino_resampled, X_val, X_teste, y_val, y_teste, colunas_relevantes)
        
        #self.buscar_melhores_hiperparametros (X_treino_resampled,y_treino_resampled)       
        #self.plotar_curva_aprendizado(DecisionTreeClassifier(criterion='entropy', max_depth=10, random_state=62))
        #self.plotar_curva_aprendizado(DecisionTreeClassifier( max_depth=10, max_features = None, min_samples_leaf = 1, min_samples_split = 5))
        #essa:
        #self.plotar_curva_aprendizado(DecisionTreeClassifier( max_depth=None, max_features = None, min_samples_leaf = 1, min_samples_split = 2))

    def buscar_melhores_hiperparametros(self, X_treino, y_treino):
        # Definir o modelo base (DecisionTreeClassifier com 'entropy' para ID3)
        modelo = DecisionTreeClassifier(criterion='entropy', random_state=42)
        
        # Definir a grade de hiperparâmetros para busca
        parametros_grid = {
            'max_depth': [3, 5, 10, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': [None, 'sqrt', 'log2'],
        }
        
        # Inicializar o GridSearchCV com validação cruzada (5 dobras)
        grid_search = GridSearchCV(
            estimator=modelo, 
            param_grid=parametros_grid, 
            scoring='accuracy', 
            cv=5, 
            n_jobs=-1, 
            verbose=2
        )
        
        # Realizar a busca pelos melhores hiperparâmetros com os dados de treino
        print("Iniciando a busca pelos melhores hiperparâmetros...")
        grid_search.fit(X_treino, y_treino)
        
        # Exibir os melhores hiperparâmetros encontrados
        print(f"Melhores hiperparâmetros encontrados: {grid_search.best_params_}")
        
        # Retornar o melhor modelo encontrado
        return grid_search.best_estimator_

if __name__ == "__main__":
    caminho_arquivo = "novo_arquivo.csv"  
    modelo = ID3Model(caminho_arquivo)
    modelo.executar()
