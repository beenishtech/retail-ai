"""Task 1: cleaning, EDA, metrics, review classification and charts."""
import os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CATEGORIES = ["Delivery", "Product Defect", "Billing", "Order Fulfillment", "Positive Feedback"]
# checked in this order; first match wins
RULES = {
    "Billing": r"refund|charged|invoice|receipt|deducted|discount|payment|\bfee\b|bill",
    "Order Fulfillment": r"missing|(wrong|different|incorrect)( \w+)? (product|item|model|colou?r)|empty|but received|only .* included",
    "Delivery": r"deliver|courier|parcel|shipment|shipping|track|arrived|\blate\b|postponed|wrong (address|location)",
    "Product Defect": r"broken|crack|stopped|switching off|hot\b|overheat|flicker|noise|does not work|not work|defect|faulty|damage",
    "Positive Feedback": r"perfectly|great|excellent|satisfied|happy|exceeded|recommend|as advertised|purchase again|good|love",
}

def classify(text):
    t = str(text).lower()
    for label, pattern in RULES.items():
        if re.search(pattern, t):
            return label
    return "Unclassified"

def load():
    orders, products, reviews = (pd.read_csv(f"data/{n}.csv") for n in ("orders", "products", "reviews"))
    log = {"raw_rows": len(orders), "duplicates_removed": int(orders.duplicated().sum()),
           "missing_order_values": int(orders.isna().sum().sum()),
           "missing_review_values": int(reviews.isna().sum().sum())}
    orders = orders.drop_duplicates().copy()
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    for c in ("city", "channel", "status"):
        orders[c] = orders[c].str.strip().str.title()
    bad = (orders.order_date.isna() | (orders.units <= 0) | ~orders.discount_pct.between(0, 100)
           | ~orders.product_id.isin(products.product_id))
    log["invalid_removed"] = int(bad.sum())
    orders = orders[~bad].merge(products, on="product_id")
    orders["gross_revenue"] = orders.units * orders.price_pkr
    orders["net_revenue"] = orders.gross_revenue * (1 - orders.discount_pct / 100)
    orders["month"] = orders.order_date.dt.strftime("%Y-%m")
    log["clean_rows"] = len(orders)
    reviews = reviews.dropna(subset=["review_text"]).drop_duplicates("review_id").copy()
    reviews["category"] = reviews.review_text.map(classify)
    reviews = reviews.merge(orders[["order_id", "product_id", "product_name", "city", "category"]]
                            .rename(columns={"category": "product_category"}), on="order_id", how="left")
    return orders, reviews, log

def metrics(orders, reviews):
    # revenue counts Completed orders only (Returned and Cancelled excluded)
    done = orders[orders.status == "Completed"]
    product = done.groupby("product_name").agg(orders=("order_id", "count"), units=("units", "sum"),
                                               gross=("gross_revenue", "sum"), net=("net_revenue", "sum"))
    delivered = orders[orders.status != "Cancelled"].groupby("product_name").order_id.count()
    product["defects"] = reviews[reviews.category == "Product Defect"].groupby("product_name").size()
    product["complaints"] = reviews[reviews.category != "Positive Feedback"].groupby("product_name").size()
    product = product.fillna({"defects": 0, "complaints": 0}).astype({"defects": int, "complaints": int})
    product["defect_rate_pct"] = (100 * product.defects / delivered).round(2)
    product["return_rate_pct"] = (100 * orders[orders.status == "Returned"].groupby("product_name").size()
                                  / delivered).round(2)
    return {
        "product": product.sort_values("net", ascending=False),
        "monthly": done.groupby("month")[["gross_revenue", "net_revenue", "units"]].sum(),
        "city": done.groupby("city").net_revenue.sum().sort_values(ascending=False),
        "category": done.groupby("category").net_revenue.sum().sort_values(ascending=False),
        "reviews": reviews.category.value_counts(),
        "channel": done.groupby("channel").agg(orders=("order_id", "count"), units=("units", "sum"),
                                              net=("net_revenue", "sum")),
        "status": orders.groupby("status").agg(orders=("order_id", "count"), value=("net_revenue", "sum")),
        "status_by_product": pd.crosstab(orders.product_name, orders.status),
        "feedback_by_category": pd.crosstab(reviews.product_category, reviews.category),
    }

def charts(m):
    os.makedirs("outputs/charts", exist_ok=True)
    def save(series, title, ylabel, name, kind="barh"):
        plt.figure(figsize=(9, 5))
        series.plot(kind=kind, color="#2a6f97", marker="o" if kind == "line" else None) if kind == "line" \
            else series.plot(kind=kind, color="#2a6f97")
        plt.title(title)
        (plt.xlabel if kind == "barh" else plt.ylabel)(ylabel)
        if kind == "barh":
            plt.ylabel("")
        plt.tight_layout()
        plt.savefig(f"outputs/charts/{name}.png", dpi=130)
        plt.close()
    p = m["product"]
    save(p.net.sort_values() / 1e6, "Net revenue by product", "PKR million", "1_product_revenue")
    save(m["monthly"].net_revenue / 1e6, "Monthly net revenue", "PKR million", "2_monthly_trend", "line")
    save(m["city"].sort_values() / 1e6, "Net revenue by city", "PKR million", "3_city_revenue")
    save(m["category"].sort_values() / 1e6, "Net revenue by category", "PKR million", "4_category_revenue")
    save(m["reviews"].sort_values(), "Reviews by class", "Reviews", "5_review_classes")
    save(p.defect_rate_pct.sort_values(), "Defect complaint rate", "% of delivered orders", "6_defect_rate")
    save(m["channel"].net / 1e6, "Online vs Store net revenue", "PKR million", "7_channel")
    save(m["status"].orders, "Orders by status", "Orders", "8_order_status")
    for table, title, name in ((m["status_by_product"][["Cancelled", "Returned"]],
                                "Cancelled and returned orders by product", "9_cancel_return"),
                               (m["feedback_by_category"], "Feedback by product category", "10_feedback_by_category")):
        table.plot(kind="bar", figsize=(9, 5), title=title)
        plt.xlabel("")
        plt.tight_layout()
        plt.savefig(f"outputs/charts/{name}.png", dpi=130)
        plt.close()

def run():
    orders, reviews, log = load()
    m = metrics(orders, reviews)
    charts(m)
    reviews[["review_id", "order_id", "review_text", "category", "product_name", "city"]].to_csv(
        "outputs/classified_reviews.csv", index=False)
    reviews[["review_id", "category"]].rename(columns={"category": "predicted_label"}).to_csv(
        "outputs/predictions.csv", index=False)
    m["channel"].to_csv("outputs/channel_sales.csv")
    m["status_by_product"].to_csv("outputs/cancelled_returned.csv")
    m["feedback_by_category"].to_csv("outputs/feedback_by_category.csv")
    m["product"].to_csv("outputs/product_metrics.csv")
    m["monthly"].to_csv("outputs/monthly_trend.csv")
    return log, m

if __name__ == "__main__":
    log, m = run()
    print("Cleaning:", log)
    for name, table in m.items():
        print(f"\n== {name} ==\n{table.to_string()}")
