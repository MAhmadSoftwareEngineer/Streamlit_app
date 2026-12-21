
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import plotly.express as px
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from datetime import date, timedelta

# -----------------------------
# 1. APP CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="Smart Inventory Agent",
    page_icon="📦",
    layout="wide"
)

Path("data").mkdir(exist_ok=True)
Path("database").mkdir(exist_ok=True)

DB = "database/inventory.db"

# -----------------------------
# 2. DATABASE
# -----------------------------

def connect():
    return sqlite3.connect(DB, check_same_thread=False)


def setup_database():

    conn = connect()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT,
            category TEXT,
            cost_price REAL,
            selling_price REAL,
            current_stock INTEGER,
            reorder_level INTEGER,
            supplier TEXT
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS sales (
            sale_id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT,
            product_id INTEGER,
            quantity INTEGER,
            unit_price REAL,
            total_amount REAL
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS reorder_requests (
            request_id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_name TEXT,
            quantity INTEGER,
            status TEXT,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def read_table(table):

    conn = connect()
    df = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    conn.close()

    return df


def initialize_data():

    conn = connect()

    count = pd.read_sql_query(
        "SELECT COUNT(*) AS n FROM products",
        conn
    )["n"][0]

    conn.close()

    if count > 0:
        return

    products = pd.DataFrame([
        [1, "Milk", "Dairy", 110, 150, 15, 20, "Supplier A"],
        [2, "Bread", "Bakery", 50, 80, 12, 15, "Supplier B"],
        [3, "Rice", "Grocery", 140, 180, 100, 30, "Supplier C"],
        [4, "Cooking Oil", "Grocery", 320, 400, 25, 15, "Supplier C"],
        [5, "Eggs", "Dairy", 200, 250, 40, 20, "Supplier A"],
        [6, "Sugar", "Grocery", 100, 130, 60, 20, "Supplier D"]
    ], columns=[
        "product_id", "product_name", "category",
        "cost_price", "selling_price", "current_stock",
        "reorder_level", "supplier"
    ])

    np.random.seed(42)

    dates = pd.date_range(
        end=pd.Timestamp.today().normalize(),
        periods=180,
        freq="D"
    )

    base = {
        1: 25, 2: 20, 3: 12,
        4: 8, 5: 18, 6: 10
    }

    rows = []

    for pid, average in base.items():

        for i, d in enumerate(dates):

            weekend = 5 if d.weekday() >= 5 else 0

            qty = max(
                0,
                int(round(
                    average + weekend
                    + i * 0.015
                    + np.random.normal(0, 3)
                ))
            )

            if qty > 0:
                price = float(
                    products.loc[
                        products.product_id == pid,
                        "selling_price"
                    ].iloc[0]
                )

                rows.append([
                    d.strftime("%Y-%m-%d"),
                    pid,
                    qty,
                    price,
                    qty * price
                ])

    sales = pd.DataFrame(
        rows,
        columns=[
            "date", "product_id", "quantity",
            "unit_price", "total_amount"
        ]
    )

    conn = connect()

    products.to_sql(
        "products", conn,
        if_exists="append", index=False
    )

    sales.to_sql(
        "sales", conn,
        if_exists="append", index=False
    )

    conn.close()


setup_database()
initialize_data()

# -----------------------------
# 3. LOAD DATA
# -----------------------------

products = read_table("products")
sales = read_table("sales")

sales["date"] = pd.to_datetime(sales["date"])

# -----------------------------
# 4. SIDEBAR
# -----------------------------

st.sidebar.title("📦 Smart Inventory")
st.sidebar.caption("Business Intelligence Agent")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Inventory",
        "Sales Analytics",
        "Demand Forecast",
        "AI Assistant",
        "Automation"
    ]
)

st.sidebar.divider()
st.sidebar.caption("Smart Inventory System v1.0")

# -----------------------------
# 5. DASHBOARD
# -----------------------------

if page == "Dashboard":

    st.title("📊 Business Dashboard")
    st.write("Real-time overview of your retail business.")

    revenue = sales["total_amount"].sum()

    units = sales["quantity"].sum()

    cost = sales.merge(
        products[["product_id", "cost_price"]],
        on="product_id"
    )

    profit = (
        (cost["unit_price"] - cost["cost_price"])
        * cost["quantity"]
    ).sum()

    low_stock = products[
        products["current_stock"]
        <= products["reorder_level"]
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Revenue", f"Rs. {revenue:,.0f}")
    c2.metric("Estimated Profit", f"Rs. {profit:,.0f}")
    c3.metric("Units Sold", f"{units:,}")
    c4.metric("Low Stock Items", len(low_stock))

    st.subheader("Daily Sales")

    daily = sales.groupby("date")[
        "total_amount"
    ].sum().reset_index()

    fig = px.line(
        daily,
        x="date",
        y="total_amount",
        title="Daily Revenue Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Performance")

    category = products.merge(
        sales.groupby("product_id")[
            "quantity"
        ].sum().reset_index(),
        on="product_id"
    )

    fig2 = px.bar(
        category,
        x="product_name",
        y="quantity",
        color="category",
        title="Product-wise Units Sold"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("⚠️ Low Stock Alerts")

    if len(low_stock):
        st.dataframe(
            low_stock[
                ["product_name", "current_stock", "reorder_level"]
            ],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("All products have sufficient stock.")

# -----------------------------
# 6. INVENTORY MANAGEMENT
# -----------------------------

elif page == "Inventory":

    st.title("📦 Inventory Management")

    st.dataframe(
        products,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Update Product Stock")

    selected = st.selectbox(
        "Select Product",
        products["product_name"].tolist()
    )

    product = products[
        products["product_name"] == selected
    ].iloc[0]

    new_stock = st.number_input(
        "New Stock Quantity",
        min_value=0,
        value=int(product["current_stock"])
    )

    if st.button("Update Stock"):

        conn = connect()

        conn.execute(
            "UPDATE products SET current_stock=? WHERE product_id=?",
            (new_stock, int(product["product_id"]))
        )

        conn.commit()
        conn.close()

        st.success("Stock updated successfully!")
        st.rerun()

# -----------------------------
# 7. SALES ANALYTICS
# -----------------------------

elif page == "Sales Analytics":

    st.title("📈 Sales Analytics")

    start = st.date_input(
        "Start Date",
        value=sales["date"].min().date()
    )

    end = st.date_input(
        "End Date",
        value=sales["date"].max().date()
    )

    filtered = sales[
        (sales["date"].dt.date >= start)
        & (sales["date"].dt.date <= end)
    ]

    st.metric(
        "Selected Revenue",
        f"Rs. {filtered['total_amount'].sum():,.0f}"
    )

    st.metric(
        "Selected Units Sold",
        int(filtered["quantity"].sum())
    )

    result = filtered.merge(
        products[["product_id", "product_name", "cost_price"]],
        on="product_id"
    )

    result["profit"] = (
        result["unit_price"] - result["cost_price"]
    ) * result["quantity"]

    st.metric(
        "Selected Estimated Profit",
        f"Rs. {result['profit'].sum():,.0f}"
    )

    st.subheader("Product Performance")

    product_sales = result.groupby(
        "product_name"
    )["quantity"].sum().reset_index()

    fig = px.bar(
        product_sales,
        x="product_name",
        y="quantity",
        title="Units Sold by Product"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download Sales Report",
        filtered.to_csv(index=False),
        file_name="sales_report.csv",
        mime="text/csv"
    )

# -----------------------------
# 8. MACHINE LEARNING
# -----------------------------

elif page == "Demand Forecast":

    st.title("🤖 Machine Learning Demand Forecast")

    df = sales.copy()

    df["day"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["weekday"] = df["date"].dt.dayofweek

    # Aggregate daily sales
    daily = df.groupby(
        ["date", "product_id"],
        as_index=False
    )["quantity"].sum()

    daily = daily.sort_values(
        ["product_id", "date"]
    )

    daily["weekday"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["day"] = daily["date"].dt.day

    daily["lag7"] = daily.groupby(
        "product_id"
    )["quantity"].shift(7)

    daily = daily.dropna()

    X = daily[
        ["product_id", "weekday", "month", "day", "lag7"]
    ]

    y = daily["quantity"]

    split = int(len(daily) * 0.8)

    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    st.metric("Model MAE", f"{mae:.2f} units")

    st.caption(
        "MAE shows the average absolute prediction error "
        "in units on the holdout dataset."
    )

    st.subheader("Next 7 Days Demand Prediction")

    forecasts = []

    for _, p in products.iterrows():

        history = daily[
            daily["product_id"] == p["product_id"]
        ].sort_values("date")

        last_date = history["date"].max()

        for i in range(1, 8):

            future = last_date + pd.Timedelta(days=i)

            previous_week = future - pd.Timedelta(days=7)

            old = history[
                history["date"] == previous_week
            ]

            lag = (
                float(old["quantity"].iloc[0])
                if len(old)
                else float(history["quantity"].tail(7).mean())
            )

            features = pd.DataFrame([{
                "product_id": int(p["product_id"]),
                "weekday": future.dayofweek,
                "month": future.month,
                "day": future.day,
                "lag7": lag
            }])

            prediction = max(
                0,
                float(model.predict(features)[0])
            )

            forecasts.append({
                "Product": p["product_name"],
                "Date": future.date(),
                "Predicted Demand": round(prediction, 1)
            })

    forecast_df = pd.DataFrame(forecasts)

    st.dataframe(
        forecast_df,
        use_container_width=True,
        hide_index=True
    )

    summary = forecast_df.groupby(
        "Product"
    )["Predicted Demand"].sum().reset_index()

    fig = px.bar(
        summary,
        x="Product",
        y="Predicted Demand",
        title="Expected Demand - Next 7 Days"
    )

    st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# 9. AI ASSISTANT - TOOL BASED
# -----------------------------

elif page == "AI Assistant":

    st.title("🧠 Business Intelligence Assistant")

    st.info(
        "Ask questions about your stock, sales and business."
    )

    question = st.text_input(
        "Ask your business question",
        placeholder="Which products need restocking?"
    )

    if st.button("Analyze"):

        if question.strip():

            q = question.lower()

            if any(x in q for x in [
                "stock", "restock", "reorder", "inventory"
            ]):

                low = products[
                    products["current_stock"]
                    <= products["reorder_level"]
                ]

                if len(low):
                    st.warning("These products need attention:")

                    st.dataframe(
                        low[
                            ["product_name", "current_stock", "reorder_level"]
                        ],
                        hide_index=True
                    )
                else:
                    st.success("No low-stock products found.")

            elif any(x in q for x in [
                "revenue", "sales", "earning"
            ]):

                st.success(
                    f"Total recorded revenue is Rs. "
                    f"{sales['total_amount'].sum():,.0f}"
                )

            elif "profit" in q:

                merged = sales.merge(
                    products[["product_id", "cost_price"]],
                    on="product_id"
                )

                profit = (
                    (merged["unit_price"] - merged["cost_price"])
                    * merged["quantity"]
                ).sum()

                st.success(
                    f"Estimated gross profit is Rs. {profit:,.0f}"
                )

            else:

                st.info(
                    "Try asking about stock, sales, revenue or profit."
                )

        else:
            st.warning("Please enter a question.")

# -----------------------------
# 10. AUTOMATION
# -----------------------------

elif page == "Automation":

    st.title("⚙️ Smart Automation Center")

    low = products[
        products["current_stock"]
        <= products["reorder_level"]
    ]

    st.subheader("Low Stock Detection")

    st.write(f"Products needing attention: {len(low)}")

    st.dataframe(
        low[
            ["product_name", "current_stock", "reorder_level", "supplier"]
        ],
        hide_index=True
    )

    st.subheader("Create Reorder Request")

    if len(low):

        selected = st.selectbox(
            "Choose product",
            low["product_name"].tolist()
        )

        p = low[
            low["product_name"] == selected
        ].iloc[0]

        quantity = st.number_input(
            "Requested quantity",
            min_value=1,
            value=max(
                1,
                int(p["reorder_level"] * 2 - p["current_stock"])
            )
        )

        if st.button("Create Purchase Request"):

            conn = connect()

            conn.execute("""
                INSERT INTO reorder_requests
                (product_name, quantity, status, created_at)
                VALUES (?, ?, ?, ?)
            """, (
                selected,
                quantity,
                "Pending Approval",
                str(date.today())
            ))

            conn.commit()
            conn.close()

            st.success("Purchase request created successfully!")

    else:
        st.success("No reorder requests required.")

    st.subheader("Previous Requests")

    requests = read_table("reorder_requests")

    if len(requests):
        st.dataframe(
            requests,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No requests created yet.")

st.sidebar.divider()
st.sidebar.success("Application is running")
