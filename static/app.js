// Global state variables
let moviesDatabase = [];
let activeRatings = {};
let selectedRatingValue = 0;
let currentAlpha = 0.5;

document.addEventListener("DOMContentLoaded", async () => {
    // Initialize UI elements and fetch data
    await fetchMovies();
    setupStarRatingInput();
    
    // Default search matches query on first movie in db
    if (moviesDatabase.length > 0) {
        document.getElementById("search-select").value = moviesDatabase[0].id;
        fetchContentMatches(moviesDatabase[0].id);
    }
    
    // Initial recommendation trigger
    triggerHybridRecommendations();
});

// Fetch all movies from the backend catalog
async function fetchMovies() {
    try {
        const response = await fetch('/api/movies');
        if (!response.ok) throw new Error("Failed to load movie catalog.");
        moviesDatabase = await response.json();

        const ratingSelect = document.getElementById("movie-select");
        const searchSelect = document.getElementById("search-select");

        ratingSelect.innerHTML = '';
        searchSelect.innerHTML = '';

        moviesDatabase.forEach(movie => {
            const opt1 = document.createElement("option");
            opt1.value = movie.id;
            opt1.innerText = `${movie.title} (${movie.year})`;
            ratingSelect.appendChild(opt1);

            const opt2 = document.createElement("option");
            opt2.value = movie.id;
            opt2.innerText = `${movie.title} (${movie.year})`;
            searchSelect.appendChild(opt2);
        });
    } catch (err) {
        console.error(err);
    }
}

// Set up interactive star rating buttons
function setupStarRatingInput() {
    const stars = document.querySelectorAll("#star-input-container .star-btn");
    stars.forEach(star => {
        star.addEventListener("click", () => {
            const val = parseInt(star.getAttribute("data-val"));
            selectedRatingValue = val;
            
            // Highlight selected stars
            stars.forEach(s => {
                const sVal = parseInt(s.getAttribute("data-val"));
                if (sVal <= val) {
                    s.classList.remove("text-slate-600");
                    s.classList.add("text-yellow-500", "glow-text-cyan");
                } else {
                    s.classList.remove("text-yellow-500", "glow-text-cyan");
                    s.classList.add("text-slate-600");
                }
            });
        });
    });
}

// Add a movie rating to active ratings state
function addActiveRating() {
    const movieSelect = document.getElementById("movie-select");
    const movieId = movieSelect.value;
    
    if (selectedRatingValue === 0) {
        alert("Please select a star rating (1 to 5) before submitting.");
        return;
    }

    activeRatings[movieId] = selectedRatingValue;
    
    // Reset star highlights
    const stars = document.querySelectorAll("#star-input-container .star-btn");
    stars.forEach(s => {
        s.classList.remove("text-yellow-500", "glow-text-cyan");
        s.classList.add("text-slate-600");
    });
    selectedRatingValue = 0;

    renderRatingsVector();
    triggerHybridRecommendations();
}

// Remove rating for a single movie
function removeRating(movieId) {
    delete activeRatings[movieId];
    renderRatingsVector();
    triggerHybridRecommendations();
}

// Clear all active user ratings
function clearRatings() {
    activeRatings = {};
    renderRatingsVector();
    triggerHybridRecommendations();
}

// Render active ratings vector in the sidebar list
function renderRatingsVector() {
    const container = document.getElementById("ratings-vector");
    container.innerHTML = '';

    const keys = Object.keys(activeRatings);
    if (keys.length === 0) {
        container.innerHTML = '<div class="text-xs text-slate-500 italic text-center py-4">No ratings added yet. Add ratings above or click a preset vector below.</div>';
        return;
    }

    keys.forEach(mid => {
        const movie = moviesDatabase.find(m => m.id === mid);
        if (!movie) return;

        const ratingVal = activeRatings[mid];
        let starsStr = '★'.repeat(ratingVal) + '☆'.repeat(5 - ratingVal);

        const card = document.createElement("div");
        card.className = "flex items-center justify-between bg-[#111622] border border-slate-800/80 rounded px-3 py-2 text-xs";
        card.innerHTML = `
            <div>
                <div class="font-semibold text-slate-200">${movie.title}</div>
                <div class="text-yellow-500 font-bold">${starsStr}</div>
            </div>
            <button onclick="removeRating('${mid}')" class="text-slate-500 hover:text-red-400 font-bold text-sm px-1">×</button>
        `;
        container.appendChild(card);
    });
}

// Load pre-built profile matrices for demonstrations
function loadPreset(presetName) {
    if (presetName === 'scifi') {
        activeRatings = {
            "M_001": 5, // Interstellar
            "M_002": 5, // Inception
            "M_004": 4  // The Matrix
        };
    } else if (presetName === 'romance') {
        activeRatings = {
            "M_012": 5, // La La Land
            "M_013": 4, // Titanic
            "M_014": 5  // The Notebook
        };
    }
    renderRatingsVector();
    triggerHybridRecommendations();
}

// Sync slider labels
function updateAlphaLabel(val) {
    currentAlpha = parseFloat(val);
    const pctContent = Math.round(currentAlpha * 100);
    const pctCollab = 100 - pctContent;
    document.getElementById("alpha-val").innerText = `${pctContent}% Content / ${pctCollab}% Collab`;
    triggerHybridRecommendations();
}

// Trigger Hybrid Recommendations API call
async function triggerHybridRecommendations() {
    const container = document.getElementById("recommendations-container");
    container.innerHTML = '<div class="col-span-2 text-center text-xs text-slate-400 py-8">Computing recommendations...</div>';

    try {
        const response = await fetch('/api/recommend/hybrid', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                ratings: activeRatings,
                alpha: currentAlpha
            })
        });

        if (!response.ok) throw new Error("Failed to calculate recommendation vector.");
        const results = await response.json();

        container.innerHTML = '';
        if (results.length === 0) {
            container.innerHTML = '<div class="col-span-2 text-center text-xs text-slate-500 py-8">No recommendations found. Expand search constraints or add ratings.</div>';
            return;
        }

        results.forEach(rec => {
            const card = document.createElement("div");
            card.className = "rec-card rounded-xl p-5 flex flex-col justify-between space-y-3 shadow-md";
            
            card.innerHTML = `
                <div>
                    <div class="flex justify-between items-start gap-2">
                        <h4 class="font-bold text-sm text-slate-100">${rec.movie.title}</h4>
                        <span class="text-[10px] bg-cyan-950/40 text-cyan-400 border border-cyan-800/40 font-semibold px-2 py-0.5 rounded uppercase">${rec.movie.year}</span>
                    </div>
                    <p class="text-[10px] text-slate-400 mt-1">Director: <b>${rec.movie.director}</b> | Genre: <b>${rec.movie.genre}</b></p>
                    <p class="text-xs text-slate-300 mt-2 line-clamp-2">${rec.movie.overview}</p>
                </div>
                <div class="pt-3 border-t border-slate-800/80 space-y-2">
                    <div class="flex justify-between items-center text-xs">
                        <span class="text-slate-400 font-semibold">Match Score:</span>
                        <strong class="text-cyan-400">${rec.score.toFixed(1)}%</strong>
                    </div>
                    <div class="w-full bg-[#07090E] h-1.5 rounded-full overflow-hidden">
                        <div class="bg-cyan-500 h-full rounded-full" style="width: ${rec.score}%"></div>
                    </div>
                    <div class="text-[10px] text-slate-400 italic">💡 ${rec.reason}</div>
                </div>
            `;
            container.appendChild(card);
        });

    } catch (err) {
        container.innerHTML = `<div class="col-span-2 text-center text-xs text-red-400 py-8">Error: ${err.message}</div>`;
    }
}

// Fetch Content-Similar Movies based on selection
async function fetchContentMatches(movieId) {
    const listContainer = document.getElementById("content-matches-list");
    listContainer.innerHTML = '<div class="text-xs text-slate-500 italic text-center py-4">Querying similar titles...</div>';

    try {
        const response = await fetch('/api/recommend/content', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ movie_id: movieId })
        });

        if (!response.ok) throw new Error("Failed to query content matches.");
        const matches = await response.json();

        listContainer.innerHTML = '';
        if (matches.length === 0) {
            listContainer.innerHTML = '<div class="text-xs text-slate-500 italic text-center py-4">No similarities calculated for this entry.</div>';
            return;
        }

        matches.forEach(item => {
            const row = document.createElement("div");
            row.className = "bg-[#111622] border border-slate-800/80 rounded-lg p-3 space-y-2";
            
            row.innerHTML = `
                <div class="flex justify-between items-center text-xs">
                    <strong class="text-slate-200">${item.movie.title}</strong>
                    <span class="text-cyan-400 font-semibold">${item.score}%</span>
                </div>
                <div class="w-full bg-[#07090E] h-1 rounded-full overflow-hidden">
                    <div class="bg-cyan-500 h-full rounded-full" style="width: ${item.score}%"></div>
                </div>
                <div class="text-[10px] text-slate-400">Genre: ${item.movie.genre}</div>
            `;
            listContainer.appendChild(row);
        });

    } catch (err) {
        listContainer.innerHTML = `<div class="text-xs text-red-400 italic text-center py-4">Error: ${err.message}</div>`;
    }
}
