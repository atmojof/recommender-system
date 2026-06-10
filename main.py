from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Dict
import os
import sys

sys.path.append(os.path.dirname(__file__))

from utils.recommender_engine import (
    load_recommender,
    get_content_recommendations,
    get_hybrid_recommendations,
    MOVIES_DB
)

app = FastAPI(
    title="Cinema Match Recommender API",
    description="A hybrid content-collaborative filtering recommender system for movies.",
    version="1.0.0"
)

# Active cache state verification on startup
try:
    cache = load_recommender()
    recommender_ready = True
except Exception as e:
    print(f"Error loading recommendation cache: {str(e)}")
    recommender_ready = False

# Input validation schemas
class ContentRecRequest(BaseModel):
    movie_id: str = Field(..., description="ID of the movie to find recommendations for")

class HybridRecRequest(BaseModel):
    ratings: Dict[str, int] = Field(..., description="Dictionary mapping movie ID to user rating (1-5)")
    alpha: float = Field(0.5, ge=0.0, le=1.0, description="Content weight multiplier. 1.0 is pure content, 0.0 is pure collaborative.")

@app.get("/api/movies")
def get_movies():
    """Retrieve all movies from catalog."""
    return MOVIES_DB

@app.post("/api/recommend/content")
def recommend_content(req: ContentRecRequest):
    """Generate recommendations similar in content to a specific movie."""
    if not recommender_ready:
        raise HTTPException(status_code=503, detail="Recommendation engine is not loaded.")
    
    try:
        recs = get_content_recommendations(req.movie_id)
        return recs
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/recommend/hybrid")
def recommend_hybrid(req: HybridRecRequest):
    """Generate personalized hybrid recommendations based on active ratings."""
    if not recommender_ready:
        raise HTTPException(status_code=503, detail="Recommendation engine is not loaded.")
    
    # Validate ratings (must be 1-5 scale)
    for mid, rating in req.ratings.items():
        if rating < 1 or rating > 5:
            raise HTTPException(status_code=400, detail=f"Rating for {mid} must be between 1 and 5.")
            
    try:
        recs = get_hybrid_recommendations(req.ratings, alpha=req.alpha)
        return recs
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Serve HTML Frontend
@app.get("/")
def serve_index():
    return FileResponse(os.path.join(os.path.dirname(__file__), 'static', 'index.html'))

# Mount static directory
app.mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), 'static')), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
