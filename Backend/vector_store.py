
import os
import chromadb
import pandas as pd

from embeddings import generate_embedding

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "products.csv")
DB_PATH = os.path.join(BASE_DIR, "chroma_db")

client = chromadb.PersistentClient(path=DB_PATH)

collection = client.get_or_create_collection(
    name="products",
    metadata={"hnsw:space": "cosine"}
)


def load_products():
    return pd.read_csv(DATA_PATH)


def index_products():
    df = load_products()

    if df.empty:
        raise ValueError("Product dataset is empty.")

    documents = []
    ids = []
    metadatas = []

    for _, row in df.iterrows():
        product_text = (
            f"Product: {row['name']}. "
            f"Category: {row['category']}. "
            f"Description: {row['description']}. "
            f"Price: {row['price']} rupees. "
            f"Rating: {row['rating']}."
        )

        ids.append(str(row["product_id"]))
        documents.append(product_text)

        metadatas.append({
            "name": str(row["name"]),
            "category": str(row["category"]),
            "price": float(row["price"]),
            "rating": float(row["rating"]),
            "description": str(row["description"])
        })

    # Remove old entries before rebuilding the index
    existing = collection.get()

    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    # Generate embeddings in one batch
    from dotenv import load_dotenv
    from google.genai import types
    from embeddings import client, EMBEDDING_MODEL

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=documents,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    vectors = [item.values for item in response.embeddings]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=vectors,
        metadatas=metadatas
    )

    return len(ids)


def search_products(query, top_k=5):
    query_vector = generate_embedding(
        query,
        task_type="RETRIEVAL_QUERY"
    )

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    products = []

    if not results["ids"] or not results["ids"][0]:
        return products

    for i in range(len(results["ids"][0])):
        products.append({
            "id": results["ids"][0][i],
            "details": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return products
