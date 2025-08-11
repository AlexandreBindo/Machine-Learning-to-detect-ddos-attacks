import pandas as pd
import time
from sklearn.ensemble import AdaBoostClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Classe para manipular o conjunto de dados e treinar o modelo AdaBoost
class ModeloAdaBoost:
    def __init__(self, arquivo_csv):
        self.dados = pd.read_csv(arquivo_csv)
        self.X = self.dados.drop('label', axis=1)  # Substitua 'label' pelo nome da coluna alvo correto
        self.y = self.dados['label']  # Substitua 'label' pelo nome da coluna alvo correto
        self.model_base = AdaBoostClassifier(n_estimators=50, algorithm='SAMME', random_state=42)

    def dividir_dados(self):
        self.X_treino, self.X_teste, self.y_treino, self.y_teste = train_test_split(self.X, self.y, test_size=0.3, random_state=42)
        self.X_treino, self.X_val, self.y_treino, self.y_val = train_test_split(self.X_treino, self.y_treino, test_size=0.3, random_state=42)

    def treinar_modelo(self, X, y):
        modelo = AdaBoostClassifier(n_estimators=50, algorithm='SAMME', random_state=42)
        modelo.fit(X, y)
        return modelo

    def selecionar_features(self):
        # Ajustar o modelo base
        self.model_base.fit(self.X_treino, self.y_treino)
        # Seleção de Features
        selector = SelectFromModel(self.model_base, prefit=True)
        self.X_treino_reduzido = selector.transform(self.X_treino)
        self.X_val_reduzido = selector.transform(self.X_val)
        self.X_teste_reduzido = selector.transform(self.X_teste)
        return selector.get_support(indices=True)

    def medir_tempo_execucao(self):
        # Medir tempo com todas as features
        inicio_todas_features = time.time()
        modelo_completo = self.treinar_modelo(self.X_treino, self.y_treino)
        y_pred_teste = modelo_completo.predict(self.X_teste)
        acuracia_todas_features = accuracy_score(self.y_teste, y_pred_teste)
        tempo_todas_features = time.time() - inicio_todas_features

        # Medir tempo com features reduzidas
        indices_features_importantes = self.selecionar_features()
        features_mantidas = self.X.columns[indices_features_importantes]
        features_excluidas = [feature for feature in self.X.columns if feature not in features_mantidas]

        print("\nFeatures mantidas:")
        print(features_mantidas.tolist())

        print("\nFeatures excluídas:")
        print(features_excluidas)

        inicio_features_importantes = time.time()
        modelo_reduzido = self.treinar_modelo(self.X_treino_reduzido, self.y_treino)
        y_pred_teste_reduzido = modelo_reduzido.predict(self.X_teste_reduzido)
        acuracia_features_importantes = accuracy_score(self.y_teste, y_pred_teste_reduzido)
        tempo_features_importantes = time.time() - inicio_features_importantes

        print(f"\nAcurácia com todas as features: {acuracia_todas_features:.4f}")
        print(f"Tempo de execução com todas as features: {tempo_todas_features:.2f} segundos")

        print(f"\nAcurácia com features importantes: {acuracia_features_importantes:.4f}")
        print(f"Tempo de execução com features importantes: {tempo_features_importantes:.2f} segundos")

# Leitura do arquivo CSV e execução do código
modelo = ModeloAdaBoost('novo_arquivo.csv')
modelo.dividir_dados()
modelo.medir_tempo_execucao()
