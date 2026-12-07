
from vector_store import index_products, search_products
from rag import generate_recommendations


def initialize_system():
    return index_products()


def search_and_recommend(query, top_k=5):

    if not query.strip():
        return [], "Please enter a search query."

    if index_count() == 0:
        return [], "Product database is empty. Please index products."

    products = search_products(query, top_k)

    answer = generate_recommendations(query, products)

    return products, answer


def index_count():
    from vector_store import collection
    return collection.count()
