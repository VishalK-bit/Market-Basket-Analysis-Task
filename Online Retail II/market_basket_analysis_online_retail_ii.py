import pandas as pd
import numpy as np
from datetime import timedelta
from mlxtend.frequent_patterns import apriori, association_rules


# 1. Load & clean the data

def load_and_merge_excel(path: str) -> pd.DataFrame:
    """Load both years from online_retail_II.xlsx and merge into one DataFrame."""
    # Read all sheets into a dict of DataFrames
    sheets = pd.read_excel(path, sheet_name=None)

    # Concatenate all sheets vertically
    df = pd.concat(sheets.values(), ignore_index=True)
    print(f"Loaded data shape (all sheets combined): {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning for Online Retail II dataset."""
    # Standardize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]

    # Try to map to standard names used in UCI
    # Adjust here if your column names differ
    invoice_col = 'InvoiceNo' if 'InvoiceNo' in df.columns else 'Invoice'
    price_col = 'UnitPrice' if 'UnitPrice' in df.columns else 'Price'
    customer_col = 'CustomerID' if 'CustomerID' in df.columns else 'Customer ID'

    # Drop rows with no customer id (cannot do RFM)
    df = df.dropna(subset=[customer_col])

    # Drop rows with no description
    if 'Description' in df.columns:
        df = df.dropna(subset=['Description'])

    # Remove cancellations: Invoice starting with 'C'
    df = df[~df[invoice_col].astype(str).str.startswith('C')]

    # Keep only positive quantities and prices
    df = df[df['Quantity'] > 0]
    df = df[df[price_col] > 0]

    # Convert InvoiceDate to datetime
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

    # Create total amount column
    df['TotalPrice'] = df['Quantity'] * df[price_col]

    # For simplicity, keep only needed columns
    df = df[[invoice_col, 'StockCode', 'Description',
             'Quantity', 'InvoiceDate', price_col,
             customer_col, 'Country', 'TotalPrice']]

    # Rename key columns to standard names used later
    df = df.rename(columns={
        invoice_col: 'InvoiceNo',
        price_col: 'UnitPrice',
        customer_col: 'CustomerID'
    })

    print(f"After cleaning, data shape: {df.shape}")
    return df


# 2. RFM segmentation

def build_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary and RFM scores per customer."""
    # Snapshot date is one day after the last purchase date
    snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)
    print(f"Snapshot date for Recency calculation: {snapshot_date.date()}")

    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,   # Recency
        'InvoiceNo': 'nunique',                                    # Frequency
        'TotalPrice': 'sum'                                        # Monetary
    })

    rfm.columns = ['Recency', 'Frequency', 'Monetary']

    # Remove customers with non-positive Monetary (very unlikely after cleaning)
    rfm = rfm[rfm['Monetary'] > 0]

    # Create RFM quartile scores
    # Recency: lower is better, so we reverse labels
    rfm['R_quartile'] = pd.qcut(rfm['Recency'], 4, labels=[4, 3, 2, 1])

    # Frequency & Monetary: higher is better
    # Use rank for Frequency to avoid many ties issues
    rfm['F_quartile'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4,
                                labels=[1, 2, 3, 4])
    rfm['M_quartile'] = pd.qcut(rfm['Monetary'], 4, labels=[1, 2, 3, 4])

    # Combine into one RFM score, e.g. "444"
    rfm['RFM_Score'] = (
        rfm['R_quartile'].astype(str) +
        rfm['F_quartile'].astype(str) +
        rfm['M_quartile'].astype(str)
    )

    # Simple segmentation based on RFM score
    def segment(row):
        score = row['RFM_Score']
        if score in ['444', '443', '434', '344']:
            return 'Champions'
        elif score[0] == '4':
            return 'Loyal'
        elif score[0] == '3':
            return 'Potential Loyalist'
        elif score[0] == '2':
            return 'At Risk'
        else:
            return 'Hibernating'

    rfm['Segment'] = rfm.apply(segment, axis=1)

    return rfm

# 3. Apriori for cross-selling

def build_basket(df: pd.DataFrame,
                 country: str = 'United Kingdom') -> pd.DataFrame:
    """
    Build a basket matrix (InvoiceNo x Description) with 0/1 values
    for use with Apriori.
    """
    # Filter by country to reduce size and focus analysis
    df_country = df[df['Country'] == country].copy()

    print(f"Transactions for {country}: {df_country.shape[0]} rows")

    # Group by InvoiceNo and Description, sum quantities
    basket = (df_country
              .groupby(['InvoiceNo', 'Description'])['Quantity']
              .sum()
              .unstack()
              .fillna(0))

    # Convert to 0/1 (whether item was bought in that invoice)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)

    print(f"Basket shape (invoices x products) for {country}: {basket.shape}")
    return basket


def run_apriori_rules(basket: pd.DataFrame,
                      min_support: float = 0.02,
                      min_lift: float = 1.0,
                      min_confidence: float = 0.3) -> pd.DataFrame:
    """
    Run Apriori and association rules on a basket matrix.
    Returns a DataFrame of rules.
    """
    print("Running Apriori...")
    frequent_itemsets = apriori(basket,
                                min_support=min_support,
                                use_colnames=True)

    print(f"Number of frequent itemsets found: {len(frequent_itemsets)}")

    rules = association_rules(frequent_itemsets,
                              metric="lift",
                              min_threshold=min_lift)

    # Filter by confidence as well
    rules = rules[rules['confidence'] >= min_confidence]

    # For easier reading, convert frozensets to strings
    rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

    # Sort by lift (higher = stronger cross-selling potential)
    rules = rules.sort_values('lift', ascending=False)

    print(f"Number of rules after filtering: {rules.shape[0]}")
    return rules

# 4. Main script

def main():
    # 1) Load & clean
    excel_path = "online_retail_II.xlsx"
    raw_df = load_and_merge_excel(excel_path)
    df = clean_data(raw_df)

    # 2) RFM
    print("\n=== Building RFM table ===")
    rfm = build_rfm_table(df)

    print("\nSample of RFM table:")
    print(rfm.head())

    print("\nCustomer segments (count):")
    print(rfm['Segment'].value_counts())

    # 3) Apriori & cross-selling
    print("\n=== Building basket and running Apriori (United Kingdom) ===")
    basket = build_basket(df, country='United Kingdom')

    # You can adjust min_support if it runs too slowly or finds too few rules
    rules = run_apriori_rules(basket,
                              min_support=0.02,
                              min_lift=1.0,
                              min_confidence=0.3)

    print("\nTop 10 cross-selling rules (by lift):")
    print(rules[['antecedents_str', 'consequents_str',
                 'support', 'confidence', 'lift']].head(10))


if __name__ == "__main__":
    main()
