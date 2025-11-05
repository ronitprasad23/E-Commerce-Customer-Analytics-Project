# E-Commerce Customer Analytics Dashboard

A comprehensive customer analytics platform for Indian e-commerce data with RFM analysis, customer segmentation, and sales performance tracking.

## Features
- **RFM Analysis**: Segment customers based on Recency, Frequency, and Monetary value
- **K-Means Clustering**: Advanced customer segmentation with 2-10 clusters
- **Sales Performance**: Track revenue, profit, and compare with targets
- **Geographic Analytics**: State and city-wise performance tracking
- **Product Insights**: Category and sub-category performance analysis
- **Customer Lifetime Value**: Identify high-value customers

## Dataset Structure
The dashboard works with three CSV files:
1. **List-of-Orders.csv**: Order ID, Order Date, CustomerName, State, City
2. **Order-Details.csv**: Order ID, Amount, Profit, Quantity, Category, Sub-Category
3. **Sales-target.csv**: Month of Order Date, Category, Target

## Installation

1. Create a virtual environment:

2. Install dependencies:

3. Place your CSV files in the project root directory

## Usage

Run the Streamlit dashboard:

The dashboard will open in your browser at `http://localhost:8501`

## Project Structure
ecommerce-analytics/
├── data/
│ ├── raw/ # Original CSV files
│ └── processed/ # Cleaned data
├── src/
│ ├── init.py
│ ├── data_preprocessing.py
│ ├── customer_segmentation.py
│ ├── analytics.py
│ └── visualizations.py
├── app.py # Main Streamlit application
├── requirements.txt
└── README.md

## Key Metrics
- Total Revenue & Profit
- Average Order Value
- Customer Segmentation (Champions, Loyal, At Risk, Lost)
- Sales vs Target Performance
- Top Products & Customers
- State-wise Performance

## Technologies Used
- **Streamlit**: Interactive web dashboard
- **Pandas**: Data manipulation
- **Plotly**: Interactive visualizations
- **Scikit-learn**: K-Means clustering
- **NumPy**: Numerical computations

## Author
Your Name

## License
MIT License

streamlit run app.py

This complete customized code is specifically designed for your Indian e-commerce datasets with 332 unique customers, 500 orders across 19 states, covering three categories (Furniture, Clothing, Electronics) with sales targets from April 2018 to March 2019.