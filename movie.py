import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movie.csv")
ratings = pd.read_csv("rating.csv")

movies['genres_str'] = movies['genres'].fillna('')

movie_ratings = ratings.groupby('movieId').agg(
    avg_rating=('rating', 'mean'),
    num_ratings=('rating', 'count')
).reset_index()

movies = movies.merge(movie_ratings, on='movieId', how='left')
movies['avg_rating'] = movies['avg_rating'].fillna(0)
movies['num_ratings'] = movies['num_ratings'].fillna(0)

tfidf = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
tfidf_matrix = tfidf.fit_transform(movies['genres_str'])

def recommend_by_genres_ml(user_genres, top_n=10):
    user_input = ' '.join([g.strip().lower() for g in user_genres])
    user_vec = tfidf.transform([user_input])
    similarity_scores = cosine_similarity(user_vec, tfidf_matrix).flatten()
    
    movies['sim_score'] = similarity_scores
    movies['final_score'] = movies['sim_score'] * movies['avg_rating'] * movies['num_ratings']
    
    recommended = movies.sort_values('final_score', ascending=False).head(top_n)
    return recommended[['title', 'genres', 'avg_rating', 'num_ratings']]

def show_recommendations():
    genres_input = entry.get()
    if not genres_input.strip():
        messagebox.showwarning("Input Error", "Please enter at least one genre.")
        return
    genres = genres_input.split(',')
    recs = recommend_by_genres_ml(genres, top_n=10)

    for row in tree.get_children():
        tree.delete(row)

    if recs.empty:
        messagebox.showinfo("No Results", "No movies found matching your genres.")
        return

    for _, row in recs.iterrows():
        tree.insert("", tk.END, values=(row['title'], row['genres'], f"{row['avg_rating']:.2f}", int(row['num_ratings'])))

root = tk.Tk()
root.title("ML-Based Movie Recommender")

tk.Label(root, text="Enter genres (comma separated):").pack(pady=5)
entry = tk.Entry(root, width=50)
entry.pack(pady=5)

tk.Button(root, text="Get Recommendations", command=show_recommendations).pack(pady=10)

columns = ("Title", "Genres", "Avg Rating", "Num Ratings")
tree = ttk.Treeview(root, columns=columns, show='headings')
for col in columns:
    tree.heading(col, text=col)
    tree.column(col, width=200 if col=="Title" else 120)

tree.pack(pady=10, fill=tk.BOTH, expand=True)

root.mainloop()