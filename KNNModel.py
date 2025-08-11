from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_selection import SelectKBest, mutual_info_classif
import numpy as np

class KNNModel:
    def __init__(self, caminho_arquivo, n_neighbors=5, num_features=10):
        self.caminho_arquivo = caminho_arquivo
        self.n_neighbors = n_neighbors
        self.num_features = num_features
        self.le = LabelEncoder()
        self.modelo = KNeighborsClassifier(n_neighbors=self.n_neighbors)

    def carregar_dados(self):
        self.dados = pd.read_csv(self.caminho_arquivo)
        self.dados['label'] = self.le.fit_transform(self.dados['label'])
        self.X = self.dados.drop(columns=['label'])
        self.y = self.dados['label']
    
    def mostrar_distribuicao_classes(self):
        rotulos_originais = self.le.inverse_transform(self.y.value_counts().index)
        contagens_originais = self.y.value_counts().tolist()
        print("Distribuição das classes antes do balanceamento:")
        for rotulo, contagem in zip(rotulos_originais, contagens_originais):
            print(f"{rotulo}: {contagem}")

    def dividir_dados(self):
        X_treino, X_temp, y_treino, y_temp = train_test_split(self.X, self.y, test_size=0.3, random_state=0)  # 70% treino, 30% temporário
        self.X_val, self.X_teste, self.y_val, self.y_teste = train_test_split(X_temp, y_temp, test_size=0.5, random_state=0)  # 15% validação, 15% teste
        self.X_treino = X_treino
        self.y_treino = y_treino

    def treinar_e_avaliar_modelo(self, X_treino, y_treino, X_val, y_val, rotulos_originais, descricao):
        self.modelo.fit(X_treino, y_treino)
        previsoes = self.modelo.predict(X_val)

        # Calculando métricas
        acuracia = accuracy_score(y_val, previsoes)
        precisao = precision_score(y_val, previsoes, average='weighted')
        recall = recall_score(y_val, previsoes, average='weighted')
        f1 = f1_score(y_val, previsoes, average='weighted')

        print(f"\nResultados {descricao}:")
        print(f"Acurácia: {acuracia:.9f}")
        print(f"Precisão: {precisao:.9f}")
        print(f"Recall: {recall:.9f}")
        print(f"F1-Score: {f1:.9f}")

        print(f"\nRelatório de Classificação {descricao}:")
        report = classification_report(y_val, previsoes, target_names=rotulos_originais, digits=9)
        print(report)

    def balancear_dados(self):
        sampler = RandomOverSampler(random_state=0)
        self.X_treino_resampled, self.y_treino_resampled = sampler.fit_resample(self.X_treino, self.y_treino)

    def selecionar_features_importantes(self):
        selector = SelectKBest(score_func=mutual_info_classif, k='all')  # Selecionar todas as features para calcular a importância
        selector.fit(self.X_treino_resampled, self.y_treino_resampled)
        scores = selector.scores_

        # Ordenando as features por importância
        feature_scores = sorted(zip(self.X.columns, scores), key=lambda x: x[1], reverse=True)
        for feature, score in feature_scores:
            print(f"{feature}: {score:.9f}")

        # Mantendo as melhores features
        top_features = [feature for feature, score in feature_scores[:self.num_features]]

        # Transformando os dados com as melhores features
        self.X_treino_reduzido = self.X_treino_resampled[top_features]
        self.X_val_reduzido = self.X_val[top_features]
        self.X_teste_reduzido = self.X_teste[top_features]

    def avaliar_modelo(self):
        # Treinando e avaliando o modelo sem balanceamento
        self.treinar_e_avaliar_modelo(self.X_treino, self.y_treino, self.X_val, self.y_val, self.le.inverse_transform(self.y.value_counts().index), "(Sem balanceamento)")

        # Treinando e avaliando o modelo com balanceamento
        self.treinar_e_avaliar_modelo(self.X_treino_resampled, self.y_treino_resampled, self.X_val, self.y_val, self.le.inverse_transform(self.y.value_counts().index), "(Com balanceamento)")

        # Treinando e avaliando o modelo com features reduzidas
        self.modelo_final_knn = KNeighborsClassifier(n_neighbors=self.n_neighbors)
        self.treinar_e_avaliar_modelo(self.X_treino_reduzido, self.y_treino_resampled, self.X_val_reduzido, self.y_val, self.le.inverse_transform(self.y.value_counts().index), "(Com features reduzidas)")

    def plotar_matriz_confusao(self, y_verdadeiro, y_predito, rotulos, titulo):
        cm = confusion_matrix(y_verdadeiro, y_predito)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=rotulos, yticklabels=rotulos)
        plt.xlabel('Predito')
        plt.ylabel('Verdadeiro')
        plt.title(titulo)
        plt.show()

    def plotar_resultados(self):
        # Plotando a matriz de confusão para os conjuntos
        self.plotar_matriz_confusao(self.y_treino_resampled, self.modelo.predict(self.X_treino_reduzido), self.le.inverse_transform(self.y.value_counts().index), 'Matriz de Confusão (Treinamento)')
        self.plotar_matriz_confusao(self.y_val, self.modelo.predict(self.X_val_reduzido), self.le.inverse_transform(self.y.value_counts().index), 'Matriz de Confusão (Validação)')
        self.plotar_matriz_confusao(self.y_teste, self.modelo.predict(self.X_teste_reduzido), self.le.inverse_transform(self.y.value_counts().index), 'Matriz de Confusão (Teste)')

    def plotar_curva_aprendizado(self):
        # Dividindo os dados em treino, validação e teste
        X_treino, X_teste, y_treino, y_teste = train_test_split(self.X, self.y, test_size=0.15, random_state=42)
        X_treino, X_valid, y_treino, y_valid = train_test_split(X_treino, y_treino, test_size=0.15, random_state=42)

        # Executando a curva de aprendizado com validação cruzada (5 dobras)
        train_sizes, train_scores, test_scores = learning_curve(self.modelo, X_treino, y_treino, cv=5, scoring='accuracy', n_jobs=-1)

        # Calculando a média e desvio padrão para treino, teste e validação
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)

        # Calculando o desempenho no conjunto de validação
        valid_scores = []
        for size in train_sizes:
            self.modelo.fit(X_treino[:size], y_treino[:size])
            valid_scores.append(self.modelo.score(X_valid, y_valid))
        valid_scores = np.array(valid_scores)

        # Calculando o desvio padrão da validação
        valid_mean = valid_scores
        valid_std = np.std(valid_scores)

        # Printando a média e desvio padrão das 5 dobras
        print("Resultados de Validação Cruzada (5 dobras):")
        print(f"Tamanho do Conjunto de Treinamento: {train_sizes}")
        print(f"Média Acurácia Treino: {train_mean}")
        print(f"Desvio Padrão Acurácia Treino: {train_std}")
        print(f"Média Acurácia Teste: {test_mean}")
        print(f"Desvio Padrão Acurácia Teste: {test_std}")
        print(f"Média Acurácia Validação: {valid_mean}")
        print(f"Desvio Padrão Acurácia Validação: {valid_std}")

        # Plotando a curva de aprendizado com médias e desvios padrão
        plt.figure(figsize=(10, 6))

        # Curva do conjunto de treino
        plt.plot(train_sizes, train_mean, 'o-', label='Acurácia Treino', color='blue')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')

        # Curva do conjunto de teste
        plt.plot(train_sizes, test_mean, 'o-', label='Acurácia Teste', color='green')
        plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.2, color='green')

        # Curva do conjunto de validação
        plt.plot(train_sizes, valid_mean, 'o-', label='Acurácia Validação', color='red')
        plt.fill_between(train_sizes, valid_mean - valid_std, valid_mean + valid_std, alpha=0.2, color='red')

        plt.title('Curva de Aprendizado')
        plt.xlabel('Tamanho do Conjunto de Treinamento')
        plt.ylabel('Acurácia')
        plt.legend(loc='best')
        plt.grid()
        plt.show()

    def executar(self):
        self.carregar_dados()
        self.mostrar_distribuicao_classes()
        self.dividir_dados()
        self.balancear_dados()
        self.selecionar_features_importantes()
        self.avaliar_modelo()
        self.plotar_resultados()
        self.plotar_curva_aprendizado()


modelo_knn = KNNModel('novo_arquivo.csv', n_neighbors=5, num_features=10)
modelo_knn.executar()
