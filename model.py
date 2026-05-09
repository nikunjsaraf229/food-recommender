import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Expanded dataset
data = {
    "name": [
        "Pizza", "Burger", "Pasta", "Biryani", "Fried Rice",
        "Paneer Butter Masala", "Sandwich", "Dosa", "Idli", "Noodles",
        "Manchurian", "Chole Bhature", "Pav Bhaji", "Tacos", "Sushi",
        "Ramen", "French Fries", "Ice Cream", "Cake", "Salad"
    ],
    "description": [
        "cheesy italian fast food",
        "grilled fast food veg nonveg",
        "italian creamy pasta",
        "spicy indian rice dish",
        "chinese fried rice",
        "indian curry paneer creamy",
        "bread snack quick meal",
        "south indian crispy dosa",
        "south indian steamed idli",
        "chinese noodles spicy",
        "chinese fried balls spicy",
        "indian spicy chole bread",
        "indian street food buttery",
        "mexican spicy crunchy",
        "japanese seafood rice",
        "japanese noodle soup",
        "fried potato snack",
        "cold dessert sweet",
        "sweet baked dessert",
        "healthy vegetable mix"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["description"])
similarity = cosine_similarity(tfidf_matrix)

def recommend_food(food):
    food = food.lower()

    if food not in df["name"].str.lower().values:
        return {"error": "Food not found. Try Pizza, Biryani, Dosa etc."}

    idx = df[df["name"].str.lower() == food].index[0]

    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Return more recommendations (top 8)
    recommendations = [df.iloc[i[0]]["name"] for i in scores[1:9]]

    return {"recommendations": recommendations}