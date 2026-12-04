import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

MODEL_ID = os.getenv("MODEL_ID", "bishesMaharjan/whisper-small-nepali")
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    if o.strip()
]
MAX_BYTES = int(os.getenv("MAX_BYTES", "2000000"))

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

asr = pipeline("automatic-speech-recognition", model=MODEL_ID, chunk_length_s=30)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/transcribe")
def transcribe(file: UploadFile = File(...)):
    data = file.file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Audio too large")
    result = asr(data, generate_kwargs={"language": "nepali", "task": "transcribe"})
    return {"text": result["text"]}