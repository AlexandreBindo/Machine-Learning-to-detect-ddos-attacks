from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report,confusion_matrix
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier
from imblearn.over_sampling import RandomOverSampler
from sklearn.feature_selection import SelectFromModel
import numpy as np

class AdaBoostModel:
    def __init__(self, caminho_arquivo):
        self.dados = pd.read_csv(caminho_arquivo)
        self.le = LabelEncoder()
        self.model_base = AdaBoostClassifier(n_estimators=50, algorithm='SAMME', random_state=42)
        self.model_final = AdaBoostClassifier(n_estimators=50, algorithm='SAMME', random_state=42)

    def preprocessar_dados(self):
        # Convertendo as labels em números
        self.dados['label'] = self.le.fit_transform(self.dados['label'])
        
        # Separando features e labels
        self.X = self.dados.drop(columns=['label'])
        self.y = self.dados['label']

        # Dividindo os dados em treino (70%), validação (15%) e teste (15%)
        X_treino, X_temp, y_treino, y_temp = train_test_split(self.X, self.y, test_size=0.3, random_state=0)
        self.X_val, self.X_teste, self.y_val, self.y_teste = train_test_split(X_temp, y_temp, test_size=0.5, random_state=0)
        self.X_treino = X_treino
        self.y_treino = y_treino

        # Mostrando distribuição das classes
        self.mostrar_distribuicao_classes()

    def mostrar_distribuicao_classes(self):
        rotulos_originais = self.le.inverse_transform(self.y.value_counts().index)
        contagens_originais = self.y.value_counts().tolist()
        print("Distribuição das classes antes do balanceamento:")
        for rotulo, contagem in zip(rotulos_originais, contagens_originais):
            print(f"{rotulo}: {contagem}")

    def treinar_e_avaliar_modelo(self, modelo, X_treino, y_treino, X_val, y_val, descricao):
        modelo.fit(X_treino, y_treino)
        previsoes = modelo.predict(X_val)
        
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
        report = classification_report(y_val, previsoes, target_names=self.le.inverse_transform(np.unique(y_val)), digits=9)
        print(report)

    def balancear_dados(self):
        # Balanceando os dados de treinamento com RandomOverSampler
        sampler = RandomOverSampler(random_state=0)
        self.X_treino_resampled, self.y_treino_resampled = sampler.fit_resample(self.X_treino, self.y_treino)

    def selecionar_features(self):
        # Seleção de Features: Removendo as menos relevantes
        selector = SelectFromModel(self.model_base, prefit=False)
        selector.fit(self.X_treino_resampled, self.y_treino_resampled)
        self.X_treino_reduzido = selector.transform(self.X_treino_resampled)
        self.X_val_reduzido = selector.transform(self.X_val)
        self.X_teste_reduzido = selector.transform(self.X_teste)

    def treinar_modelos(self):
        # Treinando e avaliando o modelo sem balanceamento
        self.treinar_e_avaliar_modelo(self.model_base, self.X_treino, self.y_treino, self.X_val, self.y_val, "(Sem balanceamento)")

        # Balanceando os dados
        self.balancear_dados()
        self.treinar_e_avaliar_modelo(self.model_base, self.X_treino_resampled, self.y_treino_resampled, self.X_val, self.y_val, "(Com balanceamento)")

        # Selecionando features
        self.selecionar_features()
        
        # Treinando e avaliando o modelo com features reduzidas
        self.treinar_e_avaliar_modelo(self.model_final, self.X_treino_reduzido, self.y_treino_resampled, self.X_val_reduzido, self.y_val, "(Com features reduzidas)")

    def avaliar_conjuntos(self):
        self.avaliar_conjunto(self.X_treino_reduzido, self.y_treino_resampled, "Treinamento")
        self.avaliar_conjunto(self.X_val_reduzido, self.y_val, "Validação")
        self.avaliar_conjunto(self.X_teste_reduzido, self.y_teste, "Teste")

    def avaliar_conjunto(self, X, y, descricao):
        previsoes = self.model_final.predict(X)
        acuracia = accuracy_score(y, previsoes)
        precisao = precision_score(y, previsoes, average='weighted')
        recall = recall_score(y, previsoes, average='weighted')
        f1 = f1_score(y, previsoes, average='weighted')

        print(f"\nAcurácia ({descricao}): {acuracia:.9f}")
        print(f"Precisão ({descricao}): {precisao:.9f}")
        print(f"Recall ({descricao}): {recall:.9f}")
        print(f"F1 Pontos ({descricao}): {f1:.9f}")

        print(f"\nRelatório de Classificação ({descricao}):")
        report = classification_report(y, previsoes, target_names=self.le.inverse_transform(np.unique(y)), digits=9)
        print(report)

         # Plotando a matriz de confusão apenas para os conjuntos reduzidos
        if descricao in ["Treinamento", "Validação", "Teste"]:
            self.plotar_matriz_confusao(y, previsoes, descricao)

    def plotar_matriz_confusao(self, y_true, y_pred, descricao):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title(f'Matriz de Confusão {descricao}')
        plt.colorbar()
        tick_marks = np.arange(len(self.le.classes_))
        plt.xticks(tick_marks, self.le.classes_, rotation=45)
        plt.yticks(tick_marks, self.le.classes_)

        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        plt.ylabel('Classe Verdadeira')
        plt.xlabel('Classe Prevista')
        plt.show()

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
        self.preprocessar_dados()
        self.treinar_modelos()
        self.avaliar_conjuntos()
        self.plotar_curva_aprendizado(self.model_final)

# Para executar o código
caminho_arquivo = 'novo_arquivo.csv'
modelo_adaboost = AdaBoostModel(caminho_arquivo)
modelo_adaboost.executar()


