# Customer Support Ticket Classifier
​
## Dataset Description
- **Source:** Custom synthetic customer support ticket dataset (`tickets.csv`) containing `540` cleaned, deduplicated tickets with `text`, `category` (`Billing`, `Technical`, `Account`, `Shipping`, `Feature Request`), and `priority` (`High`, `Medium`, `Low`).
- **Cleaning & Split:** Converted to lowercase, trimmed whitespace, removed duplicates, and split `70%` train (`378`), `15%` validation (`81`), and `15%` test (`81`) using stratified sampling.
​
## Project Files
- `Task1.py`: Dataset generation, text cleaning, class balance check, and 70/15/15 stratified split.
- `Task2.py`: Tuned TF-IDF + LogisticRegression baselines (category & priority), confusion matrices, error analysis, and `joblib` export.
- `app.py`: FastAPI serving application with `GET /`, `GET /health`, `POST /predict`, and `POST /predict-batch`.
- `test_app.py`: Automated `TestClient` tests covering health check, valid prediction, empty/whitespace `422` validation, and batch prediction.
​
## How to Run
```bash
pip install pandas scikit-learn joblib torch transformers datasets fastapi uvicorn httpx pytest
python Task1.py
python Task2.py
pytest test_app.py
uvicorn app:app --reload
```
​
## Example `curl` Commands
```bash
# Check server health
curl http://127.0.0
​
# Single ticket prediction
curl -X POST http://127.0.0 \
  -H "Content-Type: application/json" \
  -d '{"text": "I was charged twice"}'
​
# Batch prediction
curl -X POST http://127.0.0 \
  -H "Content-Type: application/json" \
  -d '{"texts": ["I was charged twice", "Production API is returning 500 error"]}'
```