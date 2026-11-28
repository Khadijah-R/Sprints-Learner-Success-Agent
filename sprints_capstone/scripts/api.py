
from fastapi import FastAPI
from pydantic import BaseModel
from textblob import TextBlob
import spacy, re

nlp = spacy.load("en_core_web_sm")
app = FastAPI(title="Sprints Learner Support NLP API")

class AnalyzeRequest(BaseModel):
    message: str
    learner_id: str | None = None

CURRICULUM = {"lesson","course","topic","module","quiz","assignment","project","explain","understand","lecture","content"}
HUMAN = {"help","stuck","struggling","cannot","can't","confused","problem","issue","difficult","frustrated","urgent"}

@app.get("/health")
def health():
    return {"status":"ok"}

@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    text = req.message.strip()
    sentiment = TextBlob(text).sentiment
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & HUMAN or sentiment.polarity < -0.25:
        route = "human_support"
    elif words & CURRICULUM:
        route = "curriculum_support"
    else:
        route = "general_support"
    label = "positive" if sentiment.polarity > 0.10 else "negative" if sentiment.polarity < -0.10 else "neutral"
    doc = nlp(text)
    entities = [{"text": e.text, "label": e.label_} for e in doc.ents]
    return {
        "learner_id": req.learner_id,
        "message": text,
        "sentiment": {"label": label, "polarity": round(sentiment.polarity,4), "subjectivity": round(sentiment.subjectivity,4)},
        "entities": entities,
        "route": route,
        "routing_note": "Prototype rules; human review required."
    }
