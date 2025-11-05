import pandas as pd
import numpy as np
from datetime import datetime

def load_and_merge_data(orders_path, details_path, targets_path):
    """
    Load and merge the three e-commerce datasets

    parameters:
    orders_path (str): Path to List-of-Orders.csv
    details.csv (str): Path to Order-Details.csv
    targets_path (str): Path to Sales-target.csv

    Returns:
    tuple: (merged_df, sales_target_df)

    """
    orders = pd.read_csv(orders_path)
    order_details = pd.read_csv(details_path)
    sales_target = pd.read_csv(targets_path)

    orders = orders.dropna()
    merged_df = pd.merge(order_details, orders, on = 'Order ID', how = 'left')

    merged_df['Order Date'] = pd.to_datetime(merged_df['Order Date'], format='%d-%m-%Y')

    merged_df['Year'] = merged_df['Order Date'].dt.year
    merged_df['Month'] = merged_df['Order Date'].dt.month
    merged_df['MonthYear'] = merged_df['Order Date'].dt.to_period('M').astype(str)
    merged_df['Quarter'] = merged_df['Order Date'].dt.quarter

    merged_df['Revenue'] = merged_df['Amount']

    # Clean sales target data

    sales_target['Month of Order Date'] = pd.to_datetime(sales_target['Month of Order Date'], format='%b-%y')

    sales_target['MonthYear'] = sales_target['Month of Order Date'].dt.to_period('M').astype(str)

    # Save cleaned data

    merged_df.to_csv('Date/Processed/cleaned_data.csv', index = False)

    sales_target.to_csv('Date/Processed/sales_target_cleaned.csv', index = False)

    return merged_df, sales_target

def get_basic_stats(df):
    """
    Get basic statistics about the dataset
    """
    stats = {
        'total_customers': df['CustomerName'].nunique(),
        'total_orders': df['Order ID'].nunique(),
        'total_transactions': len(df),
        'total_revenue': df['Amount'].sum(),
        'total_profit': df['Profit'].sum(),
        'total_quantity': df['Quantity'].sum(),
        'avg_order_value': df.groupby('Order ID')['Amount'].sum().mean(),
        'date_range': (df['Order Date'].min(), df['Order Date'].max())
    }

    return stats

def get_category_stats(df):
    """
    Get statistics by product category
    """
    category_stats = df.groupby('Category').agg({
        'Amount': 'sum',
        'Profit': 'sum',
        'Quantity': 'sum',
        'Order ID': 'nunique'
    }).reset_index()
    category_stats.columns = ['Category', 'Revenue', 'Profit', 'Quantity', 'Orders']
    return category_stats

def get_state_stats(df):
    """
    Get statistics by state
    """
    state_stats = df.groupby('State').agg({
        'Amount': 'sum',
        'Profit':  'sum',
        'Order ID': 'nunique'
    }).reset_index()
    state_stats.columns = ['State', 'Revenue', 'Profit', 'Orders']
    state_stats = state_stats.sort_values('Revenue', ascending = False)
    
    return state_stats