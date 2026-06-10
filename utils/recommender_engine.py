import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import os

# 1. Movie Dataset
MOVIES_DB = [
    {"id": "M_001", "title": "Interstellar", "genre": "Sci-Fi Drama", "director": "Christopher Nolan", "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival in a dying Earth.", "year": 2014},
    {"id": "M_002", "title": "Inception", "genre": "Sci-Fi Action", "director": "Christopher Nolan", "overview": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea.", "year": 2010},
    {"id": "M_003", "title": "The Dark Knight", "genre": "Action Crime Drama", "director": "Christopher Nolan", "overview": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological tests.", "year": 2008},
    {"id": "M_004", "title": "The Matrix", "genre": "Sci-Fi Action", "director": "Lana Wachowski", "overview": "When a beautiful stranger leads computer hacker Neo to a forbidding underworld, he discovers the shocking truth--the life he knows is a deception.", "year": 1999},
    {"id": "M_005", "title": "Blade Runner 2049", "genre": "Sci-Fi Drama Thriller", "director": "Denis Villeneuve", "overview": "A new blade runner, LAPD Officer K, unearths a long-buried secret that has the potential to plunge what's left of society into chaos.", "year": 2017},
    {"id": "M_006", "title": "Dune: Part One", "genre": "Sci-Fi Adventure Fantasy", "director": "Denis Villeneuve", "overview": "Paul Atreides, a brilliant and gifted young man born into a great destiny, must travel to the most dangerous planet in the universe to ensure his family's future.", "year": 2021},
    {"id": "M_007", "title": "Mad Max: Fury Road", "genre": "Action Sci-Fi Thriller", "director": "George Miller", "overview": "In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler in search for her homeland with the aid of a group of female prisoners.", "year": 2015},
    {"id": "M_008", "title": "John Wick", "genre": "Action Thriller Crime", "director": "Chad Stahelski", "overview": "An ex-hit-man comes out of retirement to track down the gangsters that killed his dog and took everything from him.", "year": 2014},
    {"id": "M_009", "title": "Gladiator", "genre": "Action Adventure Drama", "director": "Ridley Scott", "overview": "A former Roman General sets out to exact vengeance against the corrupt emperor who murdered his family and sent him into slavery.", "year": 2000},
    {"id": "M_010", "title": "The Shawshank Redemption", "genre": "Drama", "director": "Frank Darabont", "overview": "Over the course of several years, two convicts form a friendship, seeking consolation and, eventually, redemption through basic compassion.", "year": 1994},
    {"id": "M_011", "title": "Forrest Gump", "genre": "Drama Romance Comedy", "director": "Robert Zemeckis", "overview": "The history of the United States from the 1950s to the '70s unfolds from the perspective of an Alabama man with an IQ of 75.", "year": 1994},
    {"id": "M_012", "title": "La La Land", "genre": "Romance Drama Musical", "director": "Damien Chazelle", "overview": "While navigating their careers in Los Angeles, a pianist and an actress fall in love while attempting to reconcile their aspirations.", "year": 2016},
    {"id": "M_013", "title": "Titanic", "genre": "Romance Drama", "director": "James Cameron", "overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the luxurious, ill-fated R.M.S. Titanic.", "year": 1997},
    {"id": "M_014", "title": "The Notebook", "genre": "Romance Drama", "director": "Nick Cassavetes", "overview": "An elderly man reads to a woman with Alzheimer's from a notebook that tells the story of two young lovers separated by social differences.", "year": 2004},
    {"id": "M_015", "title": "Superbad", "genre": "Comedy", "director": "Greg Mottola", "overview": "Two co-dependent high school seniors are forced to deal with separation anxiety after their plan to stage a booze-soaked party goes awry.", "year": 2007},
    {"id": "M_016", "title": "The Hangover", "genre": "Comedy", "director": "Todd Phillips", "overview": "Three buddies wake up from a bachelor party in Las Vegas, with no memory of the previous night and the bachelor missing.", "year": 2009},
    {"id": "M_017", "title": "Toy Story", "genre": "Animation Comedy Family", "director": "John Lasseter", "overview": "A cowboy doll is profoundly threatened and jealous when a new spaceman action figure supplants him as top toy in a boy's bedroom.", "year": 1995},
    {"id": "M_018", "title": "Spirited Away", "genre": "Animation Fantasy Family Adventure", "director": "Hayao Miyazaki", "overview": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits, and where humans are changed into beasts.", "year": 2001}
]

# 2. Simulated Historical Ratings Matrix (10 Mock Users)
# Rows: Users (U_001 to U_010), Columns: Movie IDs
# Scale: 0 (unrated), 1-5 (ratings)
MOCK_USERS_RATINGS = {
    # Sci-Fi Fans
    "U_001": {"M_001": 5, "M_002": 5, "M_003": 4, "M_004": 5, "M_005": 4, "M_006": 4, "M_012": 1, "M_013": 2, "M_015": 2},
    "U_002": {"M_001": 4, "M_002": 5, "M_003": 5, "M_004": 4, "M_005": 5, "M_007": 4, "M_013": 1, "M_014": 1, "M_016": 3},
    "U_003": {"M_001": 5, "M_002": 4, "M_004": 5, "M_005": 4, "M_006": 5, "M_009": 3, "M_012": 2, "M_014": 1, "M_017": 2},
    # Romance / Drama Fans
    "U_004": {"M_001": 2, "M_003": 2, "M_010": 5, "M_011": 4, "M_012": 5, "M_013": 5, "M_014": 5, "M_015": 1, "M_018": 3},
    "U_005": {"M_002": 1, "M_005": 2, "M_010": 4, "M_011": 5, "M_012": 4, "M_013": 5, "M_014": 4, "M_016": 2, "M_017": 4},
    "U_006": {"M_004": 2, "M_006": 1, "M_010": 5, "M_011": 4, "M_012": 5, "M_013": 4, "M_014": 5, "M_017": 3, "M_018": 4},
    # Action / Thriller Fans
    "U_007": {"M_002": 4, "M_003": 5, "M_004": 4, "M_007": 5, "M_008": 5, "M_009": 5, "M_010": 3, "M_013": 1, "M_016": 4},
    "U_008": {"M_001": 3, "M_003": 4, "M_005": 3, "M_007": 5, "M_008": 5, "M_009": 4, "M_011": 3, "M_014": 2, "M_015": 3},
    # Comedy / Family Fans
    "U_009": {"M_002": 2, "M_008": 3, "M_011": 4, "M_015": 5, "M_016": 5, "M_017": 5, "M_018": 4, "M_012": 3, "M_001": 1},
    "U_010": {"M_003": 3, "M_007": 2, "M_011": 5, "M_015": 4, "M_016": 5, "M_017": 4, "M_018": 5, "M_013": 2, "M_014": 3}
}

def build_recommender():
    """Build and cache similarity matrices for content-based matching."""
    print("Building Recommendation Engine caches...")
    
    # 1. Content-based: Create TF-IDF representation of movies
    df_movies = pd.DataFrame(MOVIES_DB)
    
    # Combine feature text (genre, director, overview)
    df_movies['metadata_text'] = (
        df_movies['genre'] + " " + 
        df_movies['director'] + " " + 
        df_movies['overview']
    )
    
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df_movies['metadata_text'])
    
    # Calculate cosine similarity matrix
    content_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    model_dir = os.path.join(os.path.dirname(__file__), '..', 'model')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    # Cache TF-IDF matrices and metadata
    cache_path = os.path.join(model_dir, 'recommender_cache.joblib')
    joblib.dump({
        'content_sim': content_sim,
        'vectorizer': vectorizer,
        'tfidf_matrix': tfidf_matrix,
        'movies_db': MOVIES_DB,
        'mock_ratings': MOCK_USERS_RATINGS
    }, cache_path)
    print(f"Recommender caches saved successfully to {cache_path}")

def load_recommender():
    """Load cached similarities from disk."""
    cache_path = os.path.join(os.path.dirname(__file__), '..', 'model', 'recommender_cache.joblib')
    if not os.path.exists(cache_path):
        build_recommender()
    return joblib.load(cache_path)

def get_content_recommendations(movie_id, top_n=5):
    """Get content similarity recommendations for a single target movie."""
    cache = load_recommender()
    movies = cache['movies_db']
    sim_matrix = cache['content_sim']
    
    movie_ids = [m['id'] for m in movies]
    if movie_id not in movie_ids:
        return []
        
    idx = movie_ids.index(movie_id)
    sim_scores = list(enumerate(sim_matrix[idx]))
    # Sort descending
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    recs = []
    # Skip the movie itself (index 0)
    for index, score in sim_scores[1:top_n+1]:
        recs.append({
            "movie": movies[index],
            "score": round(float(score) * 100, 1),
            "reason": f"Similar content to {movies[idx]['title']} ({round(float(score) * 100)}% match)"
        })
    return recs

def get_hybrid_recommendations(active_ratings, top_n=6, alpha=0.5):
    """
    Produce hybrid recommendations based on active user's ratings.
    - active_ratings: dict of movie_id -> rating (1-5)
    - alpha: weight for content-based score vs collaborative score
    """
    cache = load_recommender()
    movies = cache['movies_db']
    mock_ratings = cache['mock_ratings']
    content_sim = cache['content_sim']
    
    movie_ids = [m['id'] for m in movies]
    num_movies = len(movies)
    
    # --- COLLABORATIVE FILTERING ---
    # Construct user rating vectors
    user_vectors = {}
    for uid, ratings in mock_ratings.items():
        vec = np.zeros(num_movies)
        for mid, val in ratings.items():
            idx = movie_ids.index(mid)
            vec[idx] = val
        user_vectors[uid] = vec
        
    # Active user rating vector
    active_vector = np.zeros(num_movies)
    for mid, val in active_ratings.items():
        if mid in movie_ids:
            idx = movie_ids.index(mid)
            active_vector[idx] = val
            
    # Calculate active user's similarity with mock users
    # We use Cosine Similarity
    user_similarities = {}
    active_norm = np.linalg.norm(active_vector)
    
    if active_norm > 0:
        for uid, vec in user_vectors.items():
            vec_norm = np.linalg.norm(vec)
            if vec_norm > 0:
                sim = np.dot(active_vector, vec) / (active_norm * vec_norm)
                user_similarities[uid] = sim
            else:
                user_similarities[uid] = 0
    else:
        # Default similarity if active user hasn't rated anything
        for uid in user_vectors.keys():
            user_similarities[uid] = 0.1
            
    # Predict scores for each movie based on similar users (Collaborative score)
    collab_scores = np.zeros(num_movies)
    sim_sum = sum(abs(s) for s in user_similarities.values()) + 1e-9
    
    for i in range(num_movies):
        weighted_sum = 0
        for uid, sim in user_similarities.items():
            weighted_sum += sim * user_vectors[uid][i]
        collab_scores[i] = weighted_sum / sim_sum
        
    # Normalize collab scores to [0, 1] range
    collab_min = collab_scores.min()
    collab_max = collab_scores.max()
    if collab_max - collab_min > 0:
        collab_scores = (collab_scores - collab_min) / (collab_max - collab_min)
    else:
        collab_scores = np.zeros(num_movies)
        
    # --- CONTENT-BASED FILTERING ---
    # Score each movie based on its average similarity to highly-rated movies (rated 4 or 5)
    content_scores = np.zeros(num_movies)
    liked_movie_indices = [movie_ids.index(mid) for mid, r in active_ratings.items() if r >= 4 and mid in movie_ids]
    
    if liked_movie_indices:
        for i in range(num_movies):
            # Average similarity to the user's liked movies
            sims = [content_sim[i][liked_idx] for liked_idx in liked_movie_indices]
            content_scores[i] = np.mean(sims)
    else:
        # If no highly-rated movies, check general ratings
        rated_movie_indices = [movie_ids.index(mid) for mid in active_ratings.keys() if mid in movie_ids]
        if rated_movie_indices:
            for i in range(num_movies):
                sims = [content_sim[i][ridx] * (active_ratings[movie_ids[ridx]] / 5.0) for ridx in rated_movie_indices]
                content_scores[i] = np.mean(sims)
        else:
            # Fallback to popular content/genre matching (or 0)
            content_scores = np.zeros(num_movies)
            
    # --- HYBRID SCORE COMBINATION ---
    hybrid_scores = []
    for i in range(num_movies):
        mid = movie_ids[i]
        
        # Don't recommend movies the user has already rated
        if mid in active_ratings:
            continue
            
        c_score = float(content_scores[i])
        cf_score = float(collab_scores[i])
        
        h_score = alpha * c_score + (1.0 - alpha) * cf_score
        
        # Determine recommendation explanation details
        if c_score > cf_score:
            reason = "Matches your interest in similar movies & genres."
        else:
            reason = "Highly rated by other cinema lovers with tastes like yours."
            
        hybrid_scores.append({
            "movie": movies[i],
            "score": round(h_score * 100, 1),
            "content_score": round(c_score * 100, 1),
            "collab_score": round(cf_score * 100, 1),
            "reason": reason
        })
        
    # Sort by hybrid score descending
    hybrid_scores = sorted(hybrid_scores, key=lambda x: x['score'], reverse=True)
    return hybrid_scores[:top_n]

if __name__ == '__main__':
    build_recommender()
