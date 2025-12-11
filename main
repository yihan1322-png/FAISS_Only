JSONL_PATH = os.environ.get("POLICY_JSONL_PATH", "imperial_policies.jsonl")
faiss_service = FaissService(jsonl_path=JSONL_PATH)
app = FastAPI(title="FAISS Validation Service (FAISS-only)")

class SearchRequest(BaseModel):
    query: str
    k: int | None = 5

class SearchResult(BaseModel):
    id: int
    text: str
    score: float
    item: Dict[str, Any]

class SearchResponse(BaseModel):
    results: List[SearchResult]

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/search", response_model=SearchResponse)
async def search_semantic(req: SearchRequest):
    k = req.k or 5
    results = faiss_service.search_semantic(req.query, k=k)
    return {"results": results}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))