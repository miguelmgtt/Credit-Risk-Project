# Guia de Implementação - API de Previsão de Risco de Crédito

Este documento fornece um guia completo para implementação, testes e deployment da API de Previsão de Risco de Crédito, seguindo a estrutura de projeto MLOps fornecida.

## 1. Visão Geral da Arquitetura

A API foi desenvolvida seguindo a estrutura de projeto MLOps em 4 fases:

### Fase 1: Exploração e Preparação de Dados
- Análise exploratória de dados (EDA)
- Limpeza e pré-processamento
- Feature engineering
- Divisão em conjuntos de treino/teste

### Fase 2: Desenvolvimento da API (Atual)
- Implementação de endpoints REST
- Validação de dados com Pydantic
- Integração com modelo de ML
- Documentação automática (Swagger/ReDoc)

### Fase 3: Containerização e Deployment
- Criação de Dockerfile
- Configuração de Docker Compose
- Deployment em ambiente de produção
- Monitoramento e logging

### Fase 4: Monitoramento e Otimização
- Coleta de métricas
- Alertas e notificações
- Retreinamento de modelo
- Otimização de performance

## 2. Estrutura de Arquivos

```
credit_risk_api/
├── api/
│   ├── __init__.py              # Inicialização do pacote
│   ├── main.py                  # Aplicação FastAPI principal
│   ├── schemas.py               # Modelos Pydantic
│   ├── model.py                 # Classe MockModel
│   └── utils.py                 # (Futuro) Funções auxiliares
├── model/
│   ├── trained_model.pkl        # (Futuro) Modelo treinado
│   ├── preprocessor.pkl         # (Futuro) Pré-processador
│   └── config.yaml              # (Futuro) Configurações do modelo
├── tests/
│   ├── __init__.py
│   ├── test_health.py           # (Futuro) Testes do health check
│   ├── test_predict.py          # (Futuro) Testes de predição
│   └── test_validation.py       # (Futuro) Testes de validação
├── logs/
│   └── api.log                  # (Futuro) Logs da API
├── requirements.txt             # Dependências Python
├── Dockerfile                   # (Futuro) Configuração Docker
├── docker-compose.yml           # (Futuro) Orquestração de containers
├── API_README.md               # Documentação da API
└── IMPLEMENTATION_GUIDE.md      # Este arquivo
```

## 3. Configuração Inicial

### 3.1 Ambiente Virtual

```bash
# Criar ambiente virtual
python3.11 -m venv venv

# Ativar ambiente (Linux/Mac)
source venv/bin/activate

# Ativar ambiente (Windows)
venv\Scripts\activate

# Instalar dependências
pip install -r requirements.txt
```

### 3.2 Variáveis de Ambiente

Crie um arquivo `.env` na raiz do projeto:

```env
# Configuração da API
API_HOST=0.0.0.0
API_PORT=8000
API_DEBUG=False

# Configuração do Modelo
MODEL_PATH=model/trained_model.pkl
PREPROCESSOR_PATH=model/preprocessor.pkl
PREDICTION_THRESHOLD=0.20

# Logging
LOG_LEVEL=INFO
LOG_FILE=logs/api.log

# Banco de Dados (Futuro)
DATABASE_URL=mysql://user:password@localhost/credit_risk_db
```

Carregue as variáveis em `main.py`:

```python
from dotenv import load_dotenv
import os

load_dotenv()

API_HOST = os.getenv('API_HOST', '0.0.0.0')
API_PORT = int(os.getenv('API_PORT', 8000))
PREDICTION_THRESHOLD = float(os.getenv('PREDICTION_THRESHOLD', 0.20))
```

## 4. Desenvolvimento Local

### 4.1 Executar a API

```bash
# Ativar ambiente virtual
source venv/bin/activate

# Executar servidor de desenvolvimento
python -m uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

A flag `--reload` ativa o recarregamento automático ao modificar arquivos.

### 4.2 Acessar Documentação

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI JSON: http://localhost:8000/openapi.json

### 4.3 Testar Endpoints

```bash
# Health Check
curl http://localhost:8000/health

# Predição
curl -X POST http://localhost:8000/api/v1/predict_risk \
  -H "Content-Type: application/json" \
  -d '{
    "income": 4500.00,
    "age": 35,
    "loan_amount": 15000.00,
    "credit_score": 720,
    "employment_status": "Empregado"
  }'
```

## 5. Integração com Modelo Real

### 5.1 Preparar Modelo Treinado

Após treinar o modelo na Fase 1, salve em formato `.pkl`:

```python
import joblib
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Treinar modelo
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

# Salvar modelo
joblib.dump(model, 'model/trained_model.pkl')

# Salvar pré-processador
preprocessor = Pipeline([
    ('scaler', StandardScaler()),
    ('encoder', OneHotEncoder())
])
joblib.dump(preprocessor, 'model/preprocessor.pkl')
```

### 5.2 Atualizar model.py

Descomente e atualize as funções de carregamento:

```python
def load_model(model_path: str = None) -> object:
    """Carrega o modelo de Machine Learning."""
    if model_path is None:
        model_path = os.getenv('MODEL_PATH', 'model/trained_model.pkl')
    
    try:
        import joblib
        model = joblib.load(model_path)
        logger.info(f"Modelo carregado de {model_path}")
        return model
    except FileNotFoundError:
        logger.error(f"Arquivo do modelo não encontrado: {model_path}")
        raise

def load_preprocessor(preprocessor_path: str = None):
    """Carrega o pré-processador de dados."""
    if preprocessor_path is None:
        preprocessor_path = os.getenv('PREPROCESSOR_PATH', 'model/preprocessor.pkl')
    
    try:
        import joblib
        preprocessor = joblib.load(preprocessor_path)
        logger.info(f"Pré-processador carregado de {preprocessor_path}")
        return preprocessor
    except FileNotFoundError:
        logger.error(f"Arquivo do pré-processador não encontrado: {preprocessor_path}")
        raise
```

## 6. Testes

### 6.1 Testes Unitários

Crie `tests/test_predict.py`:

```python
import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_check():
    """Testa o endpoint de saúde."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_approved():
    """Testa predição com cliente aprovado."""
    response = client.post("/api/v1/predict_risk", json={
        "income": 5000.00,
        "age": 40,
        "loan_amount": 20000.00,
        "credit_score": 800,
        "employment_status": "Empregado"
    })
    assert response.status_code == 200
    assert response.json()["credit_decision"] == "APROVADO"

def test_predict_rejected():
    """Testa predição com cliente rejeitado."""
    response = client.post("/api/v1/predict_risk", json={
        "income": 2000.00,
        "age": 28,
        "loan_amount": 50000.00,
        "credit_score": 450,
        "employment_status": "Autonomo"
    })
    assert response.status_code == 200
    assert response.json()["credit_decision"] == "REJEITADO"

def test_validation_error():
    """Testa validação de dados inválidos."""
    response = client.post("/api/v1/predict_risk", json={
        "income": -1000.00,  # Inválido
        "age": 35,
        "loan_amount": 15000.00,
        "credit_score": 720,
        "employment_status": "Empregado"
    })
    assert response.status_code == 422
```

### 6.2 Executar Testes

```bash
# Instalar pytest
pip install pytest pytest-asyncio httpx

# Executar testes
pytest tests/ -v

# Executar com cobertura
pytest tests/ --cov=api --cov-report=html
```

## 7. Containerização

### 7.1 Criar Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Instalar dependências do sistema
RUN apt-get update && apt-get install -y \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements
COPY requirements.txt .

# Instalar dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código
COPY api/ ./api/
COPY model/ ./model/

# Expor porta
EXPOSE 8000

# Comando de inicialização
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 7.2 Build e Execução

```bash
# Build da imagem
docker build -t credit-risk-api:latest .

# Executar container
docker run -p 8000:8000 credit-risk-api:latest

# Executar com variáveis de ambiente
docker run -p 8000:8000 \
  -e API_PORT=8000 \
  -e PREDICTION_THRESHOLD=0.20 \
  credit-risk-api:latest
```

### 7.3 Docker Compose

Crie `docker-compose.yml`:

```yaml
version: '3.8'

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - API_HOST=0.0.0.0
      - API_PORT=8000
      - PREDICTION_THRESHOLD=0.20
    volumes:
      - ./logs:/app/logs
    restart: unless-stopped

  # (Futuro) Banco de dados
  # db:
  #   image: mysql:8.0
  #   environment:
  #     MYSQL_ROOT_PASSWORD: root
  #     MYSQL_DATABASE: credit_risk_db
  #   ports:
  #     - "3306:3306"
```

Execute com:

```bash
docker-compose up -d
```

## 8. Deployment em Produção

### 8.1 Servidor ASGI com Gunicorn

```bash
# Instalar Gunicorn
pip install gunicorn

# Executar com Gunicorn
gunicorn api.main:app \
  --workers 4 \
  --worker-class uvicorn.workers.UvicornWorker \
  --bind 0.0.0.0:8000 \
  --timeout 120
```

### 8.2 Nginx como Proxy Reverso

```nginx
upstream credit_risk_api {
    server localhost:8000;
}

server {
    listen 80;
    server_name api.creditrisk.com;

    location / {
        proxy_pass http://credit_risk_api;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### 8.3 HTTPS com Let's Encrypt

```bash
# Instalar Certbot
sudo apt-get install certbot python3-certbot-nginx

# Gerar certificado
sudo certbot certonly --nginx -d api.creditrisk.com

# Renovação automática
sudo systemctl enable certbot.timer
```

## 9. Monitoramento e Logging

### 9.1 Configurar Logging Centralizado

```python
import logging
from pythonjsonlogger import jsonlogger

# Configurar JSON logging
logHandler = logging.StreamHandler()
formatter = jsonlogger.JsonFormatter()
logHandler.setFormatter(formatter)
logger = logging.getLogger()
logger.addHandler(logHandler)
logger.setLevel(logging.INFO)
```

### 9.2 Prometheus Metrics

```python
from prometheus_client import Counter, Histogram, generate_latest

# Métricas
prediction_counter = Counter(
    'predictions_total',
    'Total predictions',
    ['decision', 'risk_level']
)

prediction_duration = Histogram(
    'prediction_duration_seconds',
    'Prediction duration'
)

@app.get("/metrics")
def metrics():
    return generate_latest()
```

## 10. Checklist de Implementação

- [ ] Ambiente virtual criado e dependências instaladas
- [ ] API executando localmente sem erros
- [ ] Endpoints testados manualmente
- [ ] Documentação Swagger/ReDoc acessível
- [ ] Testes unitários implementados e passando
- [ ] Modelo real integrado (quando disponível)
- [ ] Variáveis de ambiente configuradas
- [ ] Dockerfile criado e testado
- [ ] Docker Compose funcionando
- [ ] Logging centralizado implementado
- [ ] Métricas Prometheus configuradas
- [ ] Nginx proxy reverso configurado
- [ ] HTTPS/TLS habilitado
- [ ] CI/CD pipeline implementado
- [ ] Documentação atualizada

## 11. Próximos Passos

1. **Integração com Banco de Dados**: Adicionar persistência de predições
2. **Autenticação e Autorização**: Implementar JWT ou OAuth2
3. **Rate Limiting**: Proteger contra abuso
4. **Caching**: Melhorar performance com Redis
5. **Webhooks**: Notificações de eventos
6. **API Versioning**: Suportar múltiplas versões
7. **Batch Predictions**: Endpoint para predições em lote
8. **Model Retraining**: Pipeline automático de retreinamento

## 12. Recursos Adicionais

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Pydantic Documentation](https://docs.pydantic.dev/)
- [Uvicorn Documentation](https://www.uvicorn.org/)
- [Docker Documentation](https://docs.docker.com/)
- [Scikit-learn Documentation](https://scikit-learn.org/)

---

**Versão**: 1.0  
**Última Atualização**: Novembro 2024  
**Autor**: Manus AI
