
import sys
import os
import html
import pandas as pd
import streamlit as st

# ==========================================
# PATH CONFIGURATION
# ==========================================

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKEND_DIR = os.path.join(ROOT_DIR, "Backend")
DATA_PATH = os.path.join(ROOT_DIR, "data", "products.csv")

sys.path.insert(0, BACKEND_DIR)

from main import initialize_system, search_and_recommend, index_count


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartShop AI | Product Search",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# CUSTOM CSS - LIGHT THEME
# ==========================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #f7f8fc !important;
    color: #1e293b !important;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Main text */
.stApp p,
.stApp label,
.stApp .stMarkdown,
.stApp li {
    color: #334155;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #eef2f7 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #1e293b !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] {
    background-color: #ffffff;
}

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #172554, #2563eb);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: #ffffff !important;
    font-size: 36px;
    font-weight: 800;
}

.hero p {
    color: #dbeafe !important;
    font-size: 17px;
}

/* Dashboard statistics */
[data-testid="stMetric"] {
    background: #ffffff !important;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}

[data-testid="stMetric"] label {
    color: #475569 !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #172554 !important;
}

/* Section headings */
.section-heading {
    color: #172554 !important;
    font-size: 25px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* Product cards */
.product-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 15px;
    padding: 20px;
    margin-bottom: 12px;
    min-height: 250px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05);
}

.product-icon {
    font-size: 38px;
    margin-bottom: 12px;
}

.product-name {
    font-size: 19px;
    font-weight: 750;
    color: #172554 !important;
    margin-bottom: 8px;
}

.product-category {
    color: #64748b !important;
    font-size: 13px;
    margin-bottom: 12px;
}

.product-price {
    font-size: 23px;
    font-weight: 750;
    color: #2563eb !important;
}

.product-description {
    color: #475569 !important;
    font-size: 13px;
    line-height: 1.6;
    margin-top: 12px;
}

/* Input labels */
.stTextInput label,
.stSelectbox label,
.stSlider label,
.stMultiSelect label {
    color: #1e293b !important;
}

/* Form and buttons */
[data-testid="stForm"] {
    background: #ffffff;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e5e7eb;
}

.stButton button,
.stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 650;
}

/* Expanders */
[data-testid="stExpander"] {
    background: #ffffff;
    border-radius: 10px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748b;
    padding: 20px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD PRODUCT CATALOG
# ==========================================

@st.cache_data
def load_catalog():
    return pd.read_csv(DATA_PATH)


try:
    catalog = load_catalog()

except Exception as error:
    st.error(f"Could not load product catalog: {error}")
    st.stop()


# ==========================================
# SESSION STATE
# ==========================================

if "initialized" not in st.session_state:
    st.session_state.initialized = False

if "products" not in st.session_state:
    st.session_state.products = []

if "answer" not in st.session_state:
    st.session_state.answer = ""

if "last_query" not in st.session_state:
    st.session_state.last_query = ""


# ==========================================
# INITIALIZE CHROMADB
# ==========================================

if not st.session_state.initialized:

    try:
        with st.spinner("Connecting to Gemini and ChromaDB..."):

            count = index_count()

            if count == 0:
                total = initialize_system()
                st.success(f"Successfully indexed {total} products!")

            else:
                st.success(f"Database ready: {count} products")

            st.session_state.initialized = True

    except Exception as error:
        st.error(f"Database initialization failed: {error}")


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🛍️ SmartShop AI")
st.sidebar.caption("Intelligent Shopping Assistant")

st.sidebar.divider()

st.sidebar.subheader("🔎 Product Filters")

categories = ["All Categories"] + sorted(
    catalog["category"].dropna().unique().tolist()
)

selected_category = st.sidebar.selectbox(
    "Choose Category",
    categories
)

min_price = float(catalog["price"].min())
max_price = float(catalog["price"].max())

if min_price < max_price:

    selected_price = st.sidebar.slider(
        "Price Range (₹)",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price),
        step=100.0
    )

else:
    selected_price = (min_price, max_price)


minimum_rating = st.sidebar.slider(
    "Minimum Rating",
    min_value=0.0,
    max_value=5.0,
    value=0.0,
    step=0.5
)


sort_option = st.sidebar.selectbox(
    "Sort Products By",
    [
        "Relevance",
        "Price: Low to High",
        "Price: High to Low",
        "Rating: High to Low"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Python, Gemini, ChromaDB and RAG"
)


# ==========================================
# HERO SECTION
# ==========================================

st.markdown("""
<div class="hero">
    <h1>🛍️ SmartShop AI</h1>
    <p>
        Discover the right products using artificial intelligence.
        Describe what you need in natural language and let AI help you
        find the perfect match.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD STATISTICS
# ==========================================

try:
    total_products = index_count()
except Exception:
    total_products = 0

col1, col2, col3 = st.columns(3)

col1.metric("Products in Catalog", len(catalog))
col2.metric("Indexed Products", total_products)
col3.metric(
    "AI Search",
    "Ready" if st.session_state.initialized else "Not Ready"
)


# ==========================================
# SEARCH SECTION
# ==========================================

st.markdown(
    '<div class="section-heading">🔎 Find Your Perfect Product</div>',
    unsafe_allow_html=True
)

with st.form("product_search_form"):

    query = st.text_input(
        "Describe the product you need",
        placeholder="Example: Comfortable headphones for online meetings"
    )

    top_k = st.slider(
        "Number of matching products",
        min_value=1,
        max_value=10,
        value=5
    )

    search_button = st.form_submit_button(
        "🚀 Search Products",
        type="primary",
        use_container_width=True
    )


# ==========================================
# SEARCH PROCESSING
# ==========================================

if search_button:

    if not query.strip():
        st.warning("Please enter a product search query.")

    elif not st.session_state.initialized:
        st.error("Product database is not ready.")

    else:
        try:
            with st.spinner(
                "AI is understanding your needs and searching products..."
            ):

                products, answer = search_and_recommend(
                    query.strip(),
                    top_k
                )

                st.session_state.products = products
                st.session_state.answer = answer
                st.session_state.last_query = query.strip()

        except Exception as error:
            st.error(f"Search failed: {error}")


# ==========================================
# DISPLAY AI RECOMMENDATIONS
# ==========================================

if st.session_state.last_query:

    st.divider()

    st.markdown(
        '<div class="section-heading">🤖 AI Recommendations</div>',
        unsafe_allow_html=True
    )

    st.info(f"Your search: {st.session_state.last_query}")

    st.markdown(st.session_state.answer)


    # ======================================
    # FILTER SEARCH RESULTS
    # ======================================

    filtered_products = []

    for product in st.session_state.products:

        item = product["metadata"]

        if (
            selected_category != "All Categories"
            and item["category"] != selected_category
        ):
            continue

        price = float(item["price"])
        rating = float(item["rating"])

        if not (
            selected_price[0] <= price <= selected_price[1]
        ):
            continue

        if rating < minimum_rating:
            continue

        filtered_products.append(product)


    # ======================================
    # SORT SEARCH RESULTS
    # ======================================

    if sort_option == "Price: Low to High":

        filtered_products.sort(
            key=lambda p: float(p["metadata"]["price"])
        )

    elif sort_option == "Price: High to Low":

        filtered_products.sort(
            key=lambda p: float(p["metadata"]["price"]),
            reverse=True
        )

    elif sort_option == "Rating: High to Low":

        filtered_products.sort(
            key=lambda p: float(p["metadata"]["rating"]),
            reverse=True
        )


    # ======================================
    # MATCHING PRODUCTS
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-heading">🛒 Matching Products</div>',
        unsafe_allow_html=True
    )

    st.caption(
        f"Showing {len(filtered_products)} products "
        f"from {len(st.session_state.products)} search results."
    )

    if filtered_products:

        columns = st.columns(3)

        category_icons = {
            "Headphones": "🎧",
            "Laptops": "💻",
            "Laptop": "💻",
            "Smartphones": "📱",
            "Mobile Phones": "📱",
            "Shoes": "👟",
            "Accessories": "⌚"
        }

        for i, product in enumerate(filtered_products):

            item = product["metadata"]

            name = html.escape(str(item["name"]))
            category = html.escape(str(item["category"]))
            description = html.escape(str(item["description"]))

            price = float(item["price"])
            rating = float(item["rating"])
            distance = float(product["distance"])

            icon = category_icons.get(
                item["category"],
                "🛍️"
            )

            with columns[i % 3]:

                st.markdown(
                    f"""
                    <div class="product-card">
                        <div class="product-icon">{icon}</div>
                        <div class="product-name">{name}</div>
                        <div class="product-category">{category}</div>
                        <div class="product-price">₹{price:,.2f}</div>
                        <div>⭐ {rating:.1f}/5</div>
                        <div class="product-description">
                            {description}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                with st.expander("View Product Details"):

                    st.write(f"**Product:** {item['name']}")
                    st.write(f"**Category:** {item['category']}")
                    st.write(f"**Price:** ₹{price:,.2f}")
                    st.write(f"**Rating:** ⭐ {rating:.1f}/5")
                    st.write(f"**Vector Distance:** {distance:.4f}")


    else:

        st.warning(
            "No products match your filters. "
            "Try changing your category, price or rating."
        )


    # ======================================
    # PRODUCT COMPARISON
    # ======================================

    st.divider()

    st.markdown(
        '<div class="section-heading">⚖️ Compare Products</div>',
        unsafe_allow_html=True
    )

    if len(filtered_products) >= 2:

        product_options = list(dict.fromkeys(
            p["metadata"]["name"] for p in filtered_products
        ))

        selected_products = st.multiselect(
            "Select products to compare",
            options=product_options,
            max_selections=4
        )

        if len(selected_products) >= 2:

            comparison_data = []

            for product in filtered_products:

                item = product["metadata"]

                if item["name"] in selected_products:

                    comparison_data.append({
                        "Product": item["name"],
                        "Category": item["category"],
                        "Price (₹)": item["price"],
                        "Rating": item["rating"],
                        "Description": item["description"]
                    })

            comparison_df = pd.DataFrame(comparison_data)

            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

    else:

        st.caption(
            "Search for at least two matching products to compare them."
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown("""
<div class="footer">
    <b>🛍️ SmartShop AI</b><br>
    Intelligent Product Discovery Platform<br><br>
    Python | Streamlit | Gemini API | ChromaDB | RAG
</div>
""", unsafe_allow_html=True)
