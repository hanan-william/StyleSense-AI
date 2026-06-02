from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("dataset.csv")

df = df[
    [
        'name',
        'colour',
        'brand',
        'img',
        'description',
        'avg_rating',
        'price'
    ]
].dropna()

# ==========================
# CREATE TAGS
# ==========================

df['tags'] = (
    df['name'].astype(str) + " " +
    df['colour'].astype(str) + " " +
    df['brand'].astype(str) + " " +
    df['description'].astype(str)
)

# ==========================
# ML MODEL
# ==========================

cv = CountVectorizer(
    max_features=5000,
    stop_words='english'
)

vectors = cv.fit_transform(df['tags']).toarray()

similarity = cosine_similarity(vectors)

# ==========================
# RECOMMENDATION ENGINE
# ==========================

def recommend(product):

    try:

        matches = df[
            df['name'].str.lower() ==
            product.lower()
        ]

        if len(matches) == 0:
            return []

        idx = matches.index[0]

        distances = similarity[idx]

        products = sorted(
            list(enumerate(distances)),
            reverse=True,
            key=lambda x: x[1]
        )[1:7]

        recommended = []

        for i in products:

            item = df.iloc[i[0]]

            reason = []

            if item['colour'] == df.iloc[idx]['colour']:
                reason.append("Similar Colour")

            if item['brand'] == df.iloc[idx]['brand']:
                reason.append("Same Brand")

            if len(reason) == 0:
                reason.append(
                    "Similar Product Description"
                )

            recommended.append({

                'name': item['name'],

                'brand': item['brand'],

                'colour': item['colour'],

                'image': item['img'],

                'rating': round(
                    item['avg_rating'],
                    1
                ),

                'price': int(
                    item['price']
                ),

                'score': round(
                    i[1] * 100,
                    2
                ),

                'reason': ", ".join(reason)

            })

        return recommended

    except Exception as e:

        print(e)

        return []

# ==========================
# COMPLETE THE LOOK
# ==========================

def complete_the_look(product_name):

    product_name = product_name.lower()

    if "kurta" in product_name:
        return [
            "White Dupatta",
            "Silver Earrings",
            "Beige Sandals"
        ]

    elif "dress" in product_name:
        return [
            "Handbag",
            "Heels",
            "Pendant Necklace"
        ]

    elif "shirt" in product_name:
        return [
            "Watch",
            "Formal Shoes",
            "Belt"
        ]

    elif "hoodie" in product_name:
        return [
            "Jeans",
            "Sneakers",
            "Cap"
        ]

    else:
        return [
            "Watch",
            "Sneakers",
            "Backpack"
        ]

# ==========================
# HOME PAGE
# ==========================

@app.route('/', methods=['GET', 'POST'])
def home():

    recommendations = []
    outfit = []

    featured = (
        df.sort_values(
            by='avg_rating',
            ascending=False
        )
        .head(8)
        .to_dict('records')
    )

    if request.method == 'POST':

        product = request.form['product']

        recommendations = recommend(product)

        outfit = complete_the_look(product)

    return render_template(
        'index.html',
        recommendations=recommendations,
        outfit=outfit,
        featured=featured
    )

# ==========================
# CATEGORY PAGE
# ==========================

@app.route('/category/<cat>')
def category(cat):

    filtered = df[
        df['name']
        .str.contains(
            cat,
            case=False,
            na=False
        )
    ].head(12)

    products = filtered.to_dict('records')

    return render_template(
        'category.html',
        category=cat,
        products=products
    )

# ==========================
# DASHBOARD
# ==========================

@app.route('/dashboard')
def dashboard():

    brands = (
        df['brand']
        .value_counts()
        .head(10)
        .to_dict()
    )

    colours = (
        df['colour']
        .value_counts()
        .head(10)
        .to_dict()
    )

    total_products = len(df)

    avg_price = round(
        df['price'].mean(),
        2
    )

    top_brand = (
        df['brand']
        .value_counts()
        .idxmax()
    )

    top_colour = (
        df['colour']
        .value_counts()
        .idxmax()
    )

    return render_template(
        'dashboard.html',
        brands=brands,
        colours=colours,
        total_products=total_products,
        avg_price=avg_price,
        top_brand=top_brand,
        top_colour=top_colour
    )

# ==========================
# FASHION ASSISTANT
# ==========================

@app.route('/chat', methods=['GET', 'POST'])
def chat():

    response = ""

    if request.method == "POST":

        message = request.form['message'].lower()

        results = df[
            df['name']
            .str.contains(
                message,
                case=False,
                na=False
            )
        ].head(5)

        if len(results) > 0:

            response = "Top Matches:\n\n"

            for item in results['name']:

                response += f"• {item}\n"

        else:

            if "college" in message:

                response = """
College Outfit:
• Oversized T-Shirt
• Jeans
• Sneakers
• Backpack
"""

            elif "interview" in message:

                response = """
Interview Outfit:
• Formal Shirt
• Black Trousers
• Formal Shoes
• Watch
"""

            elif "party" in message:

                response = """
Party Outfit:
• Stylish Dress
• Heels
• Accessories
"""

            else:

                response = """
Fashion Tips:
• Use Neutral Colours
• Match Shoes Properly
• Keep Accessories Minimal
"""

    return render_template(
        'chatbot.html',
        response=response
    )

# ==========================
# RUN
# ==========================

if __name__ == "__main__":
    app.run(debug=True)