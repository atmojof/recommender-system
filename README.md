# CineSuggest | Hybrid Movie Recommender System

An interactive, full-stack hybrid recommendation platform built to deliver personalized movie suggestions using a combination of **Content-Based Filtering** (TF-IDF metadata similarities) and **User-Based Collaborative Filtering** (ratings similarity profiles).

Built with a decoupled **FastAPI** backend and a premium **Tailwind CSS & JavaScript** cinematic command console.

---

## 🚀 Key Features

* **Interactive Preference Vector Simulator**: Allows users to rate movies (1-5 stars) and dynamically updates recommendation profiles.
* **Hybrid Weight Controller**: A real-time slider mapping the $\alpha$ parameter to balance content matching against collaborative user traits.
* **Explanation Engine**: Explains the rationale behind suggestions (e.g. *Matches your interest in similar movies & genres* vs *Highly rated by other cinema lovers with tastes like yours*).
* **Content-Similar Search**: Dedicated metadata lookup matching target movies instantly via TF-IDF cosine proximity.

---

## 📊 Mathematical Specifications

CineSuggest uses a hybrid ranking score derived from two distinct recommendation models:

$$\text{Score}_{\text{hybrid}}(m) = \alpha \cdot \text{Score}_{\text{content}}(m) + (1 - \alpha) \cdot \text{Score}_{\text{collaborative}}(m)$$

Where:
* $m$: The candidate movie.
* $\alpha$: The weight parameter ($0.0 \le \alpha \le 1.0$), adjustable on the UI slider.

### 1. Content-Based Filtering Model
Features (genres, directors, and plot overviews) are compiled into a document corpus. We compute TF-IDF vectors for each movie:
$$\mathbf{v}_m \in \mathbb{R}^V$$
The content score for a candidate movie $m$ is the average cosine similarity to all movies in the set of user-liked movies $L$ (rated 4 or 5 stars):
$$\text{Score}_{\text{content}}(m) = \frac{1}{|L|} \sum_{l \in L} \cos(\mathbf{v}_m, \mathbf{v}_l)$$
Where:
$$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$$

### 2. User-Based Collaborative Filtering Model
Given a rating matrix $R \in \mathbb{R}^{U \times M}$ containing ratings of $U$ mock users. We compute cosine similarities between the active user's rating vector $\mathbf{u}_{\text{active}}$ and all mock users $\mathbf{u}_k$:
$$\text{sim}(u_{\text{active}}, u_k) = \cos(\mathbf{u}_{\text{active}}, \mathbf{u}_k)$$
The predicted collaborative rating score for a movie $m$ is computed as:
$$\text{Score}_{\text{collaborative}}(m) = \frac{\sum_k \text{sim}(u_{\text{active}}, u_k) \cdot R_{k, m}}{\sum_k |\text{sim}(u_{\text{active}}, u_k)| + \epsilon}$$

---

## 🛠️ API Routing Specification

The FastAPI backend exposes the following RESTful endpoints:

### 1. `GET /api/movies`
Retrieves all movies in the system catalog.

### 2. `POST /api/recommend/content`
Returns content-similar movies for a selected target movie.

**Request Body (JSON):**
```json
{
  "movie_id": "M_001"
}
```

### 3. `POST /api/recommend/hybrid`
Accepts user ratings and the weight parameter $\alpha$ to return personalized suggestions.

**Request Body (JSON):**
```json
{
  "ratings": {
    "M_001": 5,
    "M_002": 4
  },
  "alpha": 0.5
}
```

---

## 📦 Local Installation & Setup

### Prerequisites
* Python 3.10+
* Git

### Step 1: Clone and Navigate
```bash
git clone https://github.com/atmojof/recommender-system.git
cd recommender-system
```

### Step 2: Set up Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Pre-Build Similarities & Caches
Generate similarity matrices:
```bash
python utils/recommender_engine.py
```

### Step 5: Start Server
```bash
python main.py
```
Open [http://localhost:8000](http://localhost:8000) in your web browser.

---

## 🐳 Docker Support

To run the application inside an isolated Docker container:

```bash
# Build Image
docker build -t recommender-system .

# Run Container
docker run -p 8000:8000 recommender-system
```
The model matrices are pre-computed during image build, enabling sub-millisecond recommendation responses.
