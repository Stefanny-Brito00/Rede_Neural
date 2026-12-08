# Rede_Neural

Classificação de Faixas de Preço de Veículos com MLP (PriceRangeMLP)Modelo tabular em PyTorch (Multilayer Perceptron, sem camadas convolucionais) treinado sobre o dataset car_price.csv (5.512 registros, sem nulos nem duplicatas) para prever três faixas de preço em Lakh definidas por quantis (q=3):
Classe 0 — Baixa: até 4,02 Lakh (1.837 amostras)Classe 1 
— Média: 4,02 a 8,40 Lakh (1.838 amostras)Classe 2 
— Alta: acima de 8,40 Lakh (1.837 amostras).

Pipeline e ArquiteturaDivisão estratificada:
Divisão estratificada: 3.858 treino (70%), 827 validação (15%) e 827 teste (15%).

Pré-processamento (ColumnTransformer ajustado no treino): StandardScaler para variáveis numéricas (kms_num, manufacture, engine_num, seats_num) e OneHotEncoder(handle_unknown="ignore") para categóricas (brand, fuel_type, transmission, ownership),
resultando em 48 features.

Rede neural (PriceRangeMLP): Linear(48 -> 128) → BatchNorm1d → ReLU → Dropout(0.25) → Linear(128 -> 64) → BatchNorm1d → ReLU → Dropout(0.20) → Linear(64 -> 3), treinada por 50 épocas com CrossEntropyLoss e Adam (lr=1e-3, weight_decay=1e-4), restaurando o melhor checkpoint de validação.

Métricas no Conjunto de Teste (827 amostras)Acurácia:

Acurácia: 78,72% (melhor validação: 77,27% | meta: 70,00%)
Perda (CrossEntropyLoss): 0,5137
Médias: Precision ponderada 0,7933 | Recall ponderado 0,7872 | F1-score ponderado 0,7887 (Macro F1: 0,7888)


Limitações Observadas na EDA:

Presença de valores extremos em price_lakh (até 99.999,00 Lakh, elevando a média para 1.702,49 frente à mediana de 5,75).Presença de engine_num = 0,00 em registros da base, candidata a limpeza ou revisão em iterações futuras.
