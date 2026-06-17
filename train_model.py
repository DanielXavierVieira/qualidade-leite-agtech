"""
train_model.py
Script de treinamento do modelo de classificação da qualidade do leite.
Utiliza Logistic Regression com StandardScaler para normalização dos dados.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

# ── 1. Leitura e renomeação das colunas ─────────────────────────────────────
df = pd.read_csv('milknew.csv')
df.columns = ['pH', 'Temperatura', 'Sabor', 'Odor', 'Gordura', 'Turbidez', 'Cor', 'Qualidade']

print(f"[OK] Dataset carregado com sucesso: {df.shape[0]} amostras, {df.shape[1]} colunas")
print(f"   Colunas: {list(df.columns)}")
print(f"   Distribuicao das classes:\n{df['Qualidade'].value_counts().to_string()}\n")

# -- 2. Separacao de recursos (X) e alvo (y) --
X = df.drop('Qualidade', axis=1)
y = df['Qualidade']

# -- 3. Normalizacao com StandardScaler --
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("[OK] StandardScaler ajustado e aplicado nos recursos.")

# -- 4. Treinamento do modelo --
modelo = LogisticRegression(max_iter=1000)
modelo.fit(X_scaled, y)

accuracy = modelo.score(X_scaled, y)
print(f"[OK] Modelo LogisticRegression treinado com sucesso!")
print(f"   Acuracia no conjunto de treino: {accuracy:.4f} ({accuracy*100:.2f}%)")

# -- 5. Salvamento do modelo e do scaler --
joblib.dump(modelo, 'modelo_leite.pkl')
joblib.dump(scaler, 'scaler_leite.pkl')
print("\n[OK] Arquivos salvos:")
print("   -> modelo_leite.pkl")
print("   -> scaler_leite.pkl")
print("\n[DONE] Treinamento concluido com sucesso!")
