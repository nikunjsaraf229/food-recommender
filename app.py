from flask import Flask, render_template, request
from model import recommend_food

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    food = request.form.get("food")
    result = recommend_food(food)

    if "error" in result:
        return render_template("index.html", error=result["error"])

    return render_template("index.html", recommendations=result["recommendations"])

if __name__ == "__main__":
    app.run(debug=True)