from flask import Flask, request, jsonify
from flasgger import Swagger
import joblib
import numpy as np
import pandas as pd
import io
from tensorflow.keras.models import load_model

# --- CONFIGURAÇÃO INICIAL ---
app = Flask(__name__)

# Configuração do Swagger
app.config['SWAGGER'] = {
    'title': 'Stock Predictor API - PETR4',
    'uiversion': 3,
    'specs_route': '/apidocs/'
}
swagger = Swagger(app)

# Carregar modelo e scaler (ajuste os caminhos se necessário)
try:
    MODELO = load_model('../models/modelo_lstm_petr4.keras')
    SCALER = joblib.load('../models/scaler_petr4.pkl')
except Exception as e:
    print(f"Erro ao carregar arquivos: {e}")

# --- ROTAS ---

@app.route('/', methods=['GET'])
def index():
    """Rota inicial"""
    return jsonify({"msg": "API de Previsão PETR4 Ativa"}), 200

@app.route('/predict', methods=['POST'])
def predict_json():
    """
    Predição via JSON
    ---
    tags:
      - Predição
    parameters:
      - in: body
        name: body
        schema:
          properties:
            precos:
              type: array
              items:
                type: number
              example: [30.5, 31.0, 30.8]
    responses:
      200:
        description: Sucesso
    """
    data = request.get_json()
    return processar_predicao(data['precos'])

@app.route('/predict/csv', methods=['POST'])
@app.route('/predict/csv', methods=['POST'])
def predict_csv():
    """ 
    Predição via CSV com tratamento de strings/vírgulas 
    ---
    tags:
      - Predição
    parameters:
      - in: formData
        name: file
        type: file
        description: Arquivo CSV contendo os últimos 60 preços
        required: true
    responses:
      200:
        description: Sucesso
    """
    if 'file' not in request.files:
        return jsonify({"msg": "Nenhum arquivo enviado"}), 400
    
    file = request.files['file']
    try:
        # 1. Lemos o CSV forçando o tipo string para não perder a vírgula
        df = pd.read_csv(io.StringIO(file.stream.read().decode("UTF8")), dtype=str)
        
        # 2. Identifica a coluna correta
        coluna = 'Close' if 'Close' in df.columns else df.columns[0]
        
        # 3. Tratamento exclusivo para converter '30,0' -> 30.0
        # Fazemos o replace da vírgula por ponto ANTES de converter para float
        precos_limpos = (
            df[coluna]
            .str.replace(',', '.', regex=False) # Troca vírgula por ponto
            .astype(float)                     # Converte para número
            .dropna()                          # Remove linhas vazias
            .tolist()                          # Transforma em lista para a função de IA
        )
        
        # 4. Chama a função de predição enviando a lista já tratada
        return processar_predicao(precos_limpos)
        
    except Exception as e:
        return jsonify({"msg": f"Erro ao processar arquivo: {str(e)}"}), 400

def processar_predicao(lista_precos):
    """Lógica compartilhada para processar a predição"""
    if len(lista_precos) < 60:
        return jsonify({"msg": f"Necessário 60 preços. Enviados: {len(lista_precos)}"}), 400
    
    # Pegar os últimos 60 e fazer o reshape
    entrada = np.array(lista_precos[-60:]).reshape(-1, 1)
    entrada_norm = SCALER.transform(entrada)
    X_input = entrada_norm.reshape(1, 60, 1)
    
    # Predição e Desnormalização
    pred_norm = MODELO.predict(X_input)
    preco_final = SCALER.inverse_transform(pred_norm)
    
    return jsonify({
        "ticker": "PETR4.SA",
        "preco_predito": round(float(preco_final[0][0]), 2),
        "unidade": "BRL"
    }), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)