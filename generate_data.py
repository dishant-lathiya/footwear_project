"""Generate a larger footwear sales CSV with 100 random records.

The generated file will have the same column names as
`footwear_sales_sample_100.csv` so it can be used for testing or
experimentation.
"""
import pandas as pd
import numpy as np
from datetime import timedelta, datetime

products = ['Sandal', 'Heel', 'Loafer', 'Boot', 'Sneaker']
brands = ['BrandA', 'BrandB', 'BrandC', 'BrandD']
sizes = list(range(5, 13))
dealers = [f'Dealer_{i}' for i in range(1, 5)]
np.random.seed(42)

rows = []
start = datetime(2023, 1, 1)
for i in range(100):
    date = start + timedelta(days=np.random.randint(0, 365))
    product = np.random.choice(products)
    brand = np.random.choice(brands)
    size = np.random.choice(sizes)
    qty = np.random.randint(1, 20)
    unit_price = round(np.random.uniform(500, 2000), 2)
    margin_pct = round(np.random.uniform(5, 25), 1)  # percent
    profit = round(qty * unit_price * margin_pct / 100, 2)
    net_profit = round(profit * np.random.uniform(0.95, 1.0), 2)
    total_revenue = round(qty * unit_price, 2)
    tax_pct = round(np.random.uniform(5, 18), 1)
    tax_amount = round(total_revenue * tax_pct / 100, 2)
    net_tax = round(tax_amount * np.random.uniform(0.95, 1.0), 2)
    dealer = np.random.choice(dealers)
    rows.append([
        date.strftime('%d-%m-%Y'), product, brand, size, qty,
        unit_price, f"{margin_pct}%", profit, net_profit,
        total_revenue, f"{tax_pct}%", tax_amount, net_tax, dealer
    ])

cols = [
    'Date', 'Product', 'Brand', 'Size', 'Quantity Sold',
    'Unit Price (₹)', 'Margin (%)', 'Profit (₹)', 'Net Profit (₹)',
    'Total Revenue (₹)', 'Tax (GST % )', 'Tax Amount (₹)',
    'Net Tax (₹)', 'Dealer'
]
df = pd.DataFrame(rows, columns=cols)
df.to_csv('data/footwear_sales_sample_100.csv', index=False)
print('Generated 100 rows to data/footwear_sales_sample_100.csv')
