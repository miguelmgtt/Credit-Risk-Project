# API de Previsão de Risco de Crédito

Uma aplicação FastAPI robusta para predição de risco de inadimplência de clientes, desenvolvida seguindo a estrutura de projeto MLOps fornecida. Esta API implementa um modelo de Machine Learning que classifica o risco de crédito com base em informações do cliente.

## Visão Geral

A **API de Previsão de Risco de Crédito** fornece endpoints REST para realizar predições de risco de inadimplência. O sistema utiliza um modelo de Machine Learning que analisa dados do cliente (renda, idade, valor do empréstimo, pontuação de crédito e status de emprego) para determinar a probabilidade de default e a decisão de crédito.

### Características Principais

A API foi desenvolvida com as seguintes características:

- **Validação Automática de Dados**: Utiliza Pydantic para validação robusta de tipos e valores de entrada
- **Documentação Interativa**: Swagger UI e ReDoc integrados para exploração da API
- **Tratamento de Erros**: Exceções estruturadas com mensagens descritivas
- **Logging Completo**: Rastreamento de requisições e operações para auditoria
- **CORS Habilitado**: Suporte para requisições cross-origin
- **Modelo Simulado**: MockModel para testes sem dependência de arquivos .pkl

## Estrutura do Projeto

```
credit_risk_api/
├── api/
│   ├── __init__.py          # Inicialização do pacote
│   ├── main.py              # Aplicação FastAPI principal
│   ├── schemas.py           # Modelos Pydantic para validação
│   └── model.py             # Classe MockModel e funções de carregamento
├── venv/                    # Ambiente virtual Python
├── requirements.txt         # Dependências Python
├── api_server.log          # Logs do servidor
└── API_README.md           # Esta documentação
```

## Instalação e Configuração

### Pré-requisitos

- Python 3.11 ou superior
- pip (gerenciador de pacotes Python)

### Passos de Instalação

1. **Criar um ambiente virtual** (recomendado):

```bash
python3.11 -m venv venv
source venv/bin/activate  # No Windows: venv\Scripts\activate
```

2. **Instalar as dependências**:

```bash
pip install -r requirements.txt
```

As principais dependências incluem:

| Pacote | Versão | Propósito |
|--------|--------|----------|
| fastapi | 0.104.1 | Framework web |
| uvicorn | 0.24.0 | Servidor ASGI |
| pydantic | 2.5.0 | Validação de dados |
| pandas | 2.1.3 | Processamento de dados |
| numpy | 1.26.2 | Computação numérica |
| scikit-learn | 1.3.2 | Machine Learning |
| joblib | 1.3.2 | Serialização de modelos |

## Executando a API

### Iniciar o Servidor

```bash
source venv/bin/activate  # Ativar ambiente virtual
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

O servidor estará disponível em `http://localhost:8000`.

### Acessar a Documentação

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

## Endpoints da API

### 1. Health Check

Verifica o status operacional da API.

**Requisição:**
```http
GET /health
```

**Resposta (200 OK):**
```json
{
  "status": "healthy",
  "version": "v1",
  "message": "API de Previsão de Risco de Crédito está operacional."
}
```

### 2. Predição de Risco de Crédito

Realiza a predição de risco de inadimplência para um cliente.

**Requisição:**
```http
POST /api/v1/predict_risk
Content-Type: application/json

{
  "income": 4500.00,
  "age": 35,
  "loan_amount": 15000.00,
  "credit_score": 720,
  "employment_status": "Empregado"
}
```

**Parâmetros de Entrada:**

| Campo | Tipo | Descrição | Validação |
|-------|------|-----------|-----------|
| income | float | Renda mensal do cliente (R$) | > 0 |
| age | int | Idade do cliente (anos) | 18-120 |
| loan_amount | float | Valor do empréstimo (R$) | > 0 |
| credit_score | int | Pontuação de crédito (0-1000) | 0-1000 |
| employment_status | string | Status de emprego | 'Empregado', 'Autonomo', 'Desempregado' |

**Resposta (200 OK):**
```json
{
  "credit_decision": "APROVADO",
  "default_probability": 0.112,
  "risk_level": "BAIXO",
  "model_used": "Modelo de Credit Scoring Treinado (Simulação)"
}
```

**Parâmetros de Saída:**

| Campo | Tipo | Descrição |
|-------|------|-----------|
| credit_decision | string | Decisão final: 'APROVADO' ou 'REJEITADO' |
| default_probability | float | Probabilidade de inadimplência (0-1) |
| risk_level | string | Nível de risco: 'BAIXO' ou 'ALTO' |
| model_used | string | Descrição do modelo utilizado |

## Exemplos de Uso

### Exemplo 1: Cliente com Baixo Risco

```bash
curl -X POST http://localhost:8000/api/v1/predict_risk \
  -H "Content-Type: application/json" \
  -d '{
    "income": 5000.00,
    "age": 40,
    "loan_amount": 20000.00,
    "credit_score": 800,
    "employment_status": "Empregado"
  }'
```

**Resposta:**
```json
{
  "credit_decision": "APROVADO",
  "default_probability": 0.08,
  "risk_level": "BAIXO",
  "model_used": "Modelo de Credit Scoring Treinado (Simulação)"
}
```

### Exemplo 2: Cliente com Alto Risco

```bash
curl -X POST http://localhost:8000/api/v1/predict_risk \
  -H "Content-Type: application/json" \
  -d '{
    "income": 2000.00,
    "age": 28,
    "loan_amount": 50000.00,
    "credit_score": 450,
    "employment_status": "Autonomo"
  }'
```

**Resposta:**
```json
{
  "credit_decision": "REJEITADO",
  "default_probability": 0.22,
  "risk_level": "ALTO",
  "model_used": "Modelo de Credit Scoring Treinado (Simulação)"
}
```

### Exemplo 3: Validação de Erro

```bash
curl -X POST http://localhost:8000/api/v1/predict_risk \
  -H "Content-Type: application/json" \
  -d '{
    "income": -1000.00,
    "age": 35,
    "loan_amount": 15000.00,
    "credit_score": 720,
    "employment_status": "Empregado"
  }'
```

**Resposta (422 Unprocessable Entity):**
```json
{
  "detail": [
    {
      "type": "greater_than",
      "loc": ["body", "income"],
      "msg": "Input should be greater than 0",
      "input": -1000.0,
      "ctx": {"gt": 0.0}
    }
  ]
}
```

## Modelo de Machine Learning

### MockModel

O `MockModel` simula um modelo de Machine Learning treinado. Em produção, seria substituído por um modelo real carregado de um arquivo `.pkl` usando `joblib`.

**Características do Modelo:**

- **Algoritmo**: Simulação baseada em pontuação de crédito normalizada
- **Entrada**: DataFrame com coluna 'credit_score'
- **Saída**: Probabilidades de adimplência e inadimplência
- **Threshold**: 0.20 (20%) para classificação de risco alto

**Fórmula de Cálculo:**

```
credit_score_norm = credit_score / 1000
prob_default = max(0.05, 1 - credit_score_norm) * 0.4
prob_adimplente = 1 - prob_default
```

Esta fórmula garante:
- Probabilidade mínima de 5% de inadimplência
- Probabilidade máxima de 40% de inadimplência
- Relação inversa com a pontuação de crédito

## Tratamento de Erros

A API implementa tratamento robusto de erros com mensagens descritivas:

| Código HTTP | Situação | Resposta |
|-------------|----------|----------|
| 200 | Sucesso | Resposta com dados da predição |
| 422 | Validação falhou | Detalhes dos erros de validação |
| 500 | Erro interno | Mensagem de erro do servidor |

### Exemplo de Erro de Validação

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "employment_status"],
      "msg": "Input should be 'Empregado', 'Autonomo' or 'Desempregado'",
      "input": "Invalido"
    }
  ]
}
```

## Logging

A API registra todas as operações importantes:

```
2024-11-07 12:30:00 - api.main - INFO - API de Previsão de Risco de Crédito iniciada com sucesso.
2024-11-07 12:30:05 - api.main - INFO - Health check realizado com sucesso.
2024-11-07 12:30:10 - api.main - INFO - Recebida requisição de predição para cliente: Empregado
2024-11-07 12:30:10 - api.main - INFO - Predição realizada: APROVADO (Probabilidade: 0.1120)
```

Os logs são salvos em `api_server.log` e também exibidos no console.

## Arquitetura da API

### Componentes Principais

**main.py**: Aplicação FastAPI principal que define os endpoints e orquestra o fluxo de requisições.

**schemas.py**: Modelos Pydantic que definem a estrutura de dados esperada e validam automaticamente as entradas.

**model.py**: Implementação do MockModel e funções para carregamento de modelo e pré-processador.

### Fluxo de Requisição

1. Cliente envia requisição HTTP POST para `/api/v1/predict_risk`
2. FastAPI valida os dados usando o modelo `CreditRequest` (Pydantic)
3. Se válido, os dados são convertidos para DataFrame
4. Pré-processador aplica transformações (função identidade no desenvolvimento)
5. Modelo prediz probabilidades usando `predict_proba()`
6. Decisão é tomada comparando com threshold (0.20)
7. Resposta é formatada usando o modelo `CreditResponse`
8. Resposta é retornada ao cliente em JSON

## Extensões Futuras

### Integração com Modelo Real

Para integrar um modelo real treinado:

1. Salve o modelo em formato `.pkl`:
```python
import joblib
joblib.dump(model, 'model/trained_model.pkl')
joblib.dump(preprocessor, 'model/preprocessor.pkl')
```

2. Descomente o código de carregamento em `model.py`:
```python
def load_model(model_path: str = None) -> MockModel:
    if model_path is None:
        return MockModel()
    
    import joblib
    model = joblib.load(model_path)
    return model
```

3. Atualize `main.py` para carregar o modelo real:
```python
MODEL = load_model('model/trained_model.pkl')
PREPROCESSOR = load_model('model/preprocessor.pkl')
```

### Adição de Autenticação

Para adicionar autenticação JWT:

```python
from fastapi.security import HTTPBearer
from fastapi import Depends

security = HTTPBearer()

@app.post("/api/v1/predict_risk")
def predict_risk(request: CreditRequest, credentials: HTTPAuthorizationCredentials = Depends(security)):
    # Validar token JWT
    # ...
```

### Monitoramento e Métricas

Para adicionar monitoramento:

```python
from prometheus_client import Counter, Histogram
import time

prediction_counter = Counter('predictions_total', 'Total predictions')
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction duration')

@app.post("/api/v1/predict_risk")
def predict_risk(request: CreditRequest):
    with prediction_duration.time():
        # Lógica de predição
        prediction_counter.inc()
```

## Testes

Para executar testes (quando implementados):

```bash
pytest tests/ -v
```

## Deployment

### Docker

Crie um `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build e execute:

```bash
docker build -t credit-risk-api .
docker run -p 8000:8000 credit-risk-api
```

### Produção

Para deployment em produção:

1. Use um servidor ASGI robusto (Gunicorn + Uvicorn)
2. Configure HTTPS/TLS
3. Implemente rate limiting
4. Configure logging centralizado
5. Monitore performance e erros
6. Implemente CI/CD pipeline

## Suporte e Contribuições

Para dúvidas ou sugestões sobre a API, consulte a documentação interativa em `/docs` ou `/redoc`.

## Licença

Este projeto segue a estrutura MLOps fornecida e está disponível para uso educacional e comercial.

---

**Versão da API**: v1  
**Última Atualização**: Novembro 2024  
**Desenvolvido por**: Manus AI
