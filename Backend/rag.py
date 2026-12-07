
import os
from dotenv import load_dotenv
from google import genai

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def generate_recommendations(query, products):

    if not products:
        return "Sorry, no matching products were found."

    context = ""

    for i, product in enumerate(products, start=1):
        item = product["metadata"]

        context += (
            f"\nProduct {i}:\n"
            f"Name: {item['name']}\n"
            f"Category: {item['category']}\n"
            f"Price: Rs. {item['price']}\n"
            f"Rating: {item['rating']}/5\n"
            f"Description: {item['description']}\n"
        )

    prompt = f"""
    You are an intelligent e-commerce product recommendation assistant.

    Customer query:
    {query}

    Retrieved product information:
    {context}

    Instructions:
    1. Recommend products based only on the retrieved information.
    2. Explain why each product matches the customer's needs.
    3. Mention actual product names, prices and ratings.
    4. Never invent product details or prices.
    5. If none of the retrieved products is a good match,
       clearly explain that.
    6. Keep the response friendly and easy to understand.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    return response.text or "No recommendation was generated."
