import pandas as pd
import numpy as np

def calculate_rfm(df):
    """
    Calculate RFM (Recency, Frequency, Monetary) values for customers
    
    Parameters:
    df (pd.DataFrame): Merged transaction data
    
    Returns:
    pd.DataFrame: RFM dataframe with scores
    """
    # Set snapshot date as one day after the last transaction
    snapshot_date = df['Order Date'].max() + pd.DateOffset(days=1)
    
    # Calculate RFM metrics
    rfm = df.groupby('CustomerName').agg({
        'Order Date': lambda x: (snapshot_date - x.max()).days,
        'Order ID': 'nunique',
        'Amount': 'sum'
    })
    
    # Rename columns - THIS IS CRITICAL
    rfm.columns = ['Recency', 'Frequency', 'MonetaryValue']
    
    # Reset index to make CustomerName a column
    rfm = rfm.reset_index()
    
    return rfm

def calculate_rfm_scores(rfm):
    """
    Calculate RFM scores on a 1-5 scale
    
    Parameters:
    rfm (pd.DataFrame): RFM dataframe
    
    Returns:
    pd.DataFrame: RFM dataframe with scores
    """
    # Calculate quantile-based scores
    rfm['R_Score'] = pd.qcut(rfm['Recency'], 5, labels=[5, 4, 3, 2, 1], duplicates='drop')
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop')
    rfm['M_Score'] = pd.qcut(rfm['MonetaryValue'].rank(method='first'), 5, labels=[1, 2, 3, 4, 5], duplicates='drop')  # ✅ Fixed: 'M_Score' not 'M_Scores', 'duplicates' not 'diplicates'
    
    # Convert to numeric
    rfm['R_Score'] = rfm['R_Score'].astype(int)
    rfm['F_Score'] = rfm['F_Score'].astype(int)
    rfm['M_Score'] = rfm['M_Score'].astype(int)
    
    # Calculate overall RFM score
    rfm['RFM_Score'] = (rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']) / 3
    rfm['RFM_Score'] = rfm['RFM_Score'].round(2)
    
    return rfm


def segment_customers_rfm(rfm):
    """
    Segment customers based on RFM scores

    parameters:
    rfm (pd.DataFrame): RFM dataframe with RFM_Score

    Returns:
    pd.DataFrame: RFM dataframe withbcustomer segments
    """

    rfm['Customer_Segment'] = np.where(rfm['RFM_Score'] >= 4.5, "Champions", np.where(rfm['RFM_Score'] >= 4, "Loyal Customers", np.where(rfm['RFM_Score'] >= 3, "Potential Loyalists", np.where(rfm['RFM_Score'] >= 2, 'At Risk', 'Lost Customers'))))

    return rfm

def calculate_customer_lifetime_value(df):
    """
    Calculate Customer Lifetime Value (CLV)
    """
    clv = df.groupby('CustomerName').agg({
        'Amount': 'sum',
        'Order ID': 'nunique',
        'Profit': 'sum'
    })

    clv['AverageOrderValue'] = clv['Amount'] / clv['Order ID']

    clv.columns = ['TotalRevenue', 'TotalOrders', 'TotalProfit', 'AverageOrderValue']

    return clv.sort_values('TotalRevenue', ascending = False)

def calculate_monthly_revenue(df):
    """
    Calculate monthly revenue trends
    """
    monthly_revenue = df.groupby('MonthYear').agg({
        'Amount': 'sum',
        'Profit': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    monthly_revenue.columns = ['MonthYear', 'Revenue', 'Profit', 'Orders']

    return monthly_revenue

def calculate_category_performance(df):
    """
    Calculate category-wise performance
    """
    category_perf = df.groupby('Category').agg({
        'Amount': 'sum',
        'Profit': 'sum',
        'Quantity': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    category_perf.columns = ['Category', 'Revenue', 'Profit', 'Quantity', 'Orders']

    category_perf['ProfitMergin'] = (category_perf['Profit'] / category_perf['Revenue'] * 100).round(2)

    return category_perf

def get_top_products(df, top_n = 10):
    """
    Get top selling products by subcategory
    """
    top_products = df.groupby('Sub-Category').agg({
        'Amount': 'sum',
        'Quantity': 'sum',
        'Profit': 'sum'
    }).sort_values('Amount', ascending = False).head(top_n)

    return top_products

def get_top_customers(df, top_n = 10):
    """
    Get top customers by revenue
    """

    top_customers = df.groupby('CustomerName').agg({
        'Amount': 'sum',
        'Profit': 'sum',
        'Order ID': 'nunique'
    }).sort_values('Amount', ascending = False).head(top_n)

    top_customers.columns = ['Revenue', 'Profit', 'Orders'] 

    return top_customers

def compare_sales_vs_target(df, sales_target):
    """
    Compare actual sales with targets
    """

    # Calculate actual sales vy category and month

    actual_sales = df.groupby(['MonthYear', 'Category'])['Amount'].sum().reset_index()

    actual_sales.columns = ['MonthYear', 'Category', 'ActualSales']

    # Merge with targets

    comparison = pd.merge(sales_target[['MonthYear', 'Category', 'Target']], actual_sales, on = ['MonthYear', 'Category'], how= 'left')

    # Fill missing actual sales with 0

    comparison['ActualSales'] = comparison['ActualSales'].fillna(0)

    #Calculate Variance

    comparison['Variance'] = comparison['ActualSales'] - comparison['Target']

    comparison['VariancePercent'] = ((comparison['Variance'] / comparison['Target']) * 100).round(2)

    return comparison