import joblib
import torch
from typing import List
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="Support Ticket Classifier API")
   
tokenizer = AutoTokenizer.from_pretrained("models/distilbert_category")
bert_model = AutoModelForSequenceClassification.from_pretrained("models/distilbert_category")
bert_model.eval()
priority_model = joblib.load("models/priority_baseline.joblib")

class TicketRequest(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def must_have_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Ticket text cannot be empty")
        return value.strip()

class BatchTicketRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)

class TicketPrediction(BaseModel):
    category: str
    priority: str
    confidence: float

def classify_ticket(clean_text: str) -> TicketPrediction:
    inputs = tokenizer(clean_text, return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        logits = bert_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        conf, pred_idx = torch.max(probs, dim=-1)

    category = bert_model.config.id2label[pred_idx.item()]
    priority = str(priority_model.predict([clean_text.lower()])[0])
    return TicketPrediction(
        category=category,
        priority=priority,
        confidence=round(float(conf.item()), 2),
    )

@app.get("/")
def root():
    return {"message": "Ticket Classifier API is running. Go to /docs to test."}

@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/predict", response_model=TicketPrediction)
def predict_ticket(request: TicketRequest):
    return classify_ticket(request.text)

@app.post("/predict-batch", response_model=List[TicketPrediction])
def predict_ticket_batch(request: BatchTicketRequest):
    return [classify_ticket(item.strip()) for item in request.texts if item.strip()]