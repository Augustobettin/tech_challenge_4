# Tech Challenge - Fase 4: Machine Learning para Predição de Ativos (PETR4)

## 1. Introdução
Este projeto faz parte do Tech Challenge da Fase 4. O objetivo é desenvolver uma pipeline completa de Ciência de Dados para prever o preço de fechamento das ações da Petrobras (**PETR4.SA**), desde a coleta e tratamento dos dados até a disponibilização de uma API de predição em produção.

## 2. Documentação do Modelo (Deep Learning)

Para este desafio, optamos por uma rede neural recorrente do tipo **LSTM (Long Short-Term Memory)**, que é ideal para séries temporais por sua capacidade de aprender dependências de longo prazo e identificar padrões em sequências históricas.

### Especificações Técnicas:
* **Lookback (Janela):** 60 dias (o modelo analisa os últimos 3 meses de pregão para prever o próximo dia).
* **Camadas:** 2 camadas LSTM com camadas de **Dropout** intercaladas para evitar o overfitting.
* **Escalabilidade:** Os dados foram normalizados utilizando o `MinMaxScaler` (intervalo 0 a 1) para otimizar a convergência da rede.
* **Critério de Parada:** Foi utilizado *Early Stopping* com restauração dos melhores pesos para garantir a melhor versão do modelo.

### Resultados e Métricas de Avaliação
O modelo foi avaliado no conjunto de teste utilizando dados que ele nunca viu durante o treinamento. Os resultados obtidos foram:

| Métrica | Valor | Interpretação |
| :--- | :--- | :--- |
| **MAE** | R$ 0,00 | Erro médio absoluto em Reais |
| **RMSE** | R$ 0,00 | Raiz do erro quadrático (penaliza erros grandes) |
| **MAPE** | 0,00% | Erro percentual médio em relação ao preço real |
| **R² Score**| 0,0000 | Coeficiente de determinação (Aderência do modelo) |

---

## 3. Análise Visual de Desempenho

### Curva de Viés e Variância
Este gráfico demonstra o histórico de treinamento. A linha vertical marca o **melhor epoch** selecionado, onde o erro de validação foi o menor possível antes de começar a divergir (overfitting).

![Curva de Aprendizado](caminho_da_sua_imagem_vies_variancia.png)
*Legenda: Comparação entre Loss de Treino e Validação.*

### Real vs. Predito
O gráfico abaixo mostra o quão próximo as predições do modelo chegaram dos preços reais de fechamento da PETR4 no período de teste.

![Gráfico Real vs Predito](caminho_da_sua_imagem_real_predito.png)
*Legenda: A linha destacada representa o fechamento real e a linha pontilhada a predição da LSTM.*

---

## 4. Documentação da API (Flask + Swagger)

A API foi construída em Flask e documentada com Swagger para facilitar o consumo por outros desenvolvedores ou sistemas de BI.

### Endpoints
* **`POST /predict`**: Aceita um JSON contendo uma lista de 60 preços de fechamento.
* **`POST /predict/csv`**: Aceita o upload de um arquivo `.csv`. 
    * **Diferencial:** O endpoint trata automaticamente arquivos no padrão brasileiro (onde o decimal é separado por vírgula, ex: `34,50`).

### Interface Swagger (Documentação Viva)
Abaixo, a exemplificação do uso da API para predição via arquivo CSV:

![Documentação Swagger](caminho_da_sua_imagem_swagger.png)
*Legenda: Interface Swagger permitindo o upload do arquivo e retornando a predição em tempo real.*

---

## 5. Como Executar o Projeto

1. **Pré-requisitos:**
   ```bash
   pip install -r requirements.txt

2. **Treinamento:**
    O arquivo model.ipynb realiza o pré-processamento e gera os arquivos modelo_lstm_petr4.keras e scaler_petr4.pkl.

3. **Execução da API:**
    ```Bash
    python app_api.py

Acesse a documentação em: http://127.0.0.1:5000/apidocs/