import streamlit as st
import pandas as pd
import plotly.express as px
from src.data_preprocessing import (load_and_merge_data, get_basic_stats, get_category_stats, get_state_stats)
from src.analytics import (calculate_rfm, calculate_rfm_scores, segment_customers_rfm,
                           calculate_customer_lifetime_value, calculate_monthly_revenue,
                           calculate_category_performance, get_top_products, 
                           get_top_customers, compare_sales_vs_target)
from src.customer_segmentation import (perform_kmeans_clustering, get_cluster_summary,
                                      find_optimal_clusters)
from src.visualizations import (plot_customer_segments, plot_cluster_distribution,
                                plot_monthly_revenue, plot_category_performance,
                                plot_top_products, plot_state_performance,
                                plot_sales_vs_target, plot_cluster_characteristics,
                                plot_elbow_curve)

# Page configuration
st.set_page_config(
    page_title='E-Commerce Customer Analytics Dashboard',
    page_icon='🛒',
    layout="wide",
    initial_sidebar_state='expanded'
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #12121c;
    }
    .stMetric {
        background-color: #081f0e;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.title('🛒 E-Commerce Customer Analytics Dashboard')
st.markdown('### Comprehensive Analytics for Order, Customer & Sales Performance')
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("⚙️ Dashboard Settings")
    
    # File upload options
    st.subheader("📁 Upload Your Data")
    uploaded_orders = st.file_uploader("List of Orders (CSV)", type=['csv'], key='orders')
    uploaded_details = st.file_uploader("Order Details (CSV)", type=['csv'], key='details')
    uploaded_targets = st.file_uploader("Sales Targets (CSV)", type=['csv'], key='targets')
    
    # Number of clusters
    n_clusters = st.slider("Number of Customer Clusters", min_value=2, max_value=10, value=4)
    
    # Top N Filter
    top_n = st.slider("Top N Items to Display", min_value=5, max_value=20, value=10)
    
    st.markdown("---")
    st.markdown('### 📊 Dashboard Features')
    st.info("""
    - **RFM Analysis**: Customer segmentation based on purchase behaviour
    - **Revenue Analytics**: Track sales trends and performance
    - **Target Comparison**: Monitor sales vs targets
    - **Geographic Insights**: State-wise performance
    - **Product Analytics**: Best performing categories
    """)

# Load and process data
@st.cache_data
def load_data(orders_file=None, details_file=None, targets_file=None):
    try:
        if orders_file is not None and details_file is not None and targets_file is not None:
            # Read directly from uploaded files (no temp files needed)
            orders = pd.read_csv(orders_file)
            order_details = pd.read_csv(details_file)
            sales_target = pd.read_csv(targets_file)
            
            # Drop missing values from orders
            orders = orders.dropna()
            
            # Merge orders with order details
            df = pd.merge(order_details, orders, on='Order ID', how='left')
            
            # Convert Order Date to datetime
            df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y')
            
            # Create additional date columns
            df['Year'] = df['Order Date'].dt.year
            df['Month'] = df['Order Date'].dt.month
            df['MonthYear'] = df['Order Date'].dt.to_period('M').astype(str)
            df['Quarter'] = df['Order Date'].dt.quarter
            df['Revenue'] = df['Amount']
            
            # Clean sales target data
            sales_target['Month of Order Date'] = pd.to_datetime(sales_target['Month of Order Date'], format='%b-%y')
            sales_target['MonthYear'] = sales_target['Month of Order Date'].dt.to_period('M').astype(str)
            
            return df, sales_target
        else:
            # Load from default location
            df, sales_target = load_and_merge_data(
                'List-of-Orders.csv',
                'Order-Details.csv',
                'Sales-target.csv'
            )
            return df, sales_target
    except FileNotFoundError:
        st.error("❌ CSV files not found in project directory. Please upload files using the sidebar.")
        return None, None
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return None, None

df, sales_target = load_data(uploaded_orders, uploaded_details, uploaded_targets)

if df is not None and sales_target is not None:
    stats = get_basic_stats(df)
    
    # Display key metrics
    st.header('📊 Key Performance Indicators')
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Revenue", f"₹{stats['total_revenue']:,.0f}")
    
    with col2:
        st.metric('Total Profit', f"₹{stats['total_profit']:,.0f}", 
                 delta=f"{(stats['total_profit']/stats['total_revenue']*100):.1f}%")
    
    with col3:
        st.metric('Total Orders', f"{stats['total_orders']:,}")
    
    with col4:
        st.metric('Unique Customers', f"{stats['total_customers']:,}")
    
    with col5:
        st.metric("Avg Order Value", f"₹{stats['avg_order_value']:,.0f}")
    
    st.markdown("---")
    
    # Revenue Analysis Section
    st.header('💰 Revenue & Profit Analysis')
    tab1, tab2, tab3 = st.tabs(['📈 Trends', '📦 Categories', '🎯 Targets'])
    
    with tab1:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            monthly_revenue = calculate_monthly_revenue(df)
            fig_revenue = plot_monthly_revenue(monthly_revenue)
            st.plotly_chart(fig_revenue, use_container_width=True)
        
        with col2:
            st.subheader('Monthly Stats')
            st.dataframe(monthly_revenue, use_container_width=True, height=400)
    
    with tab2:
        category_perf = calculate_category_performance(df)
        col1, col2 = st.columns(2)
        
        with col1:
            fig_category = plot_category_performance(category_perf)
            st.plotly_chart(fig_category, use_container_width=True)
        
        with col2:
            st.subheader('Category Performance Summary')
            st.dataframe(category_perf, use_container_width=True)
    
    with tab3:
        comparison = compare_sales_vs_target(df, sales_target)
        fig_target = plot_sales_vs_target(comparison)
        st.plotly_chart(fig_target, use_container_width=True)
        
        st.subheader('Detailed Target Comparison')
        st.dataframe(comparison.tail(20), use_container_width=True)
    
    st.markdown('---')
    
    # RFM Analysis Section
    st.header('🎯 Customer RFM Analysis')
    
    with st.spinner('Calculating RFM metrics...'):
        rfm = calculate_rfm(df)
        rfm = calculate_rfm_scores(rfm)
        rfm = segment_customers_rfm(rfm)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader('RFM Scores Sample')
        st.dataframe(rfm[['Recency', 'Frequency', 'MonetaryValue', 'RFM_Score', 'Customer_Segment']].head(15),
                    use_container_width=True)
    
    with col2:
        st.subheader('Customer Segments Distribution')
        fig_segments = plot_customer_segments(rfm)
        st.plotly_chart(fig_segments, use_container_width=True)
    
    st.markdown('---')
    
    # Customer Clustering Section
    st.header("👥 Customer Clustering & Segmentation")
    tab1, tab2 = st.tabs(["🔍 Cluster Analysis", "📊 Elbow Method"])
    
    with tab1:
        with st.spinner("Performing K-Means clustering..."):
            rfm, kmeans = perform_kmeans_clustering(rfm, n_clusters=n_clusters)
            cluster_summary = get_cluster_summary(rfm)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Cluster Distribution")
            fig_clusters = plot_cluster_distribution(rfm)
            st.plotly_chart(fig_clusters, use_container_width=True)
        
        with col2:
            st.subheader("Cluster Characteristics")
            fig_char = plot_cluster_characteristics(cluster_summary)
            st.plotly_chart(fig_char, use_container_width=True)
        
        st.subheader("Cluster Summary Statistics")
        st.dataframe(cluster_summary, use_container_width=True)
    
    with tab2:
        st.subheader("Finding Optimal Number of Clusters")
        with st.spinner("Calculating elbow curve..."):
            inertia = find_optimal_clusters(rfm, max_clusters=10)
            fig_elbow = plot_elbow_curve(inertia)
            st.plotly_chart(fig_elbow, use_container_width=True)
        
        st.info("💡 The optimal number of clusters is where the curve 'elbows' - typically around 3-5 clusters for this dataset.")
    
    st.markdown("---")
    
    # Top Performers Section
    st.header('🏆 Top Performers Analysis')
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f'Top {top_n} Products by Revenue')
        top_products = get_top_products(df, top_n=top_n)
        fig_products = plot_top_products(top_products)
        st.plotly_chart(fig_products, use_container_width=True)
    
    with col2:
        st.subheader(f'Top {top_n} Customers by Revenue')
        top_customers = get_top_customers(df, top_n=top_n)
        st.dataframe(top_customers, use_container_width=True, height=400)
    
    st.markdown('---')
    
    # Geographic Analysis
    st.header('🗺️ Geographic Performance')
    state_stats = get_state_stats(df)
    col1, col2 = st.columns([2, 1])
    
    with col1:
        fig_states = plot_state_performance(state_stats)
        st.plotly_chart(fig_states, use_container_width=True)
    
    with col2:
        st.subheader('State Performance Summary')
        st.dataframe(state_stats.head(10), use_container_width=True, height=400)
    
    st.markdown('---')
    
    # Customer Lifetime Value
    st.header('💎 Customer Lifetime Value Analysis')
    clv = calculate_customer_lifetime_value(df)
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader(f'Top {top_n} Customers by CLV')
        st.dataframe(clv.head(top_n), use_container_width=True)
    
    with col2:
        st.subheader('CLV Distribution')
        fig_clv = px.histogram(clv, x='TotalRevenue', nbins=30, 
                              title='Customer Lifetime Value Distribution',
                              labels={'TotalRevenue': 'Total Revenue'})
        st.plotly_chart(fig_clv, use_container_width=True)
    
    st.markdown('---')
    
    # Download processed data
    st.header('📥 Download Processed Data')
    col1, col2, col3 = st.columns(3)
    
    with col1:
        csv_rfm = rfm.to_csv(index=True)
        st.download_button(
            label='Download RFM Analysis',
            data=csv_rfm,
            file_name='rfm_analysis.csv',
            mime='text/csv'
        )
    
    with col2:
        csv_clv = clv.to_csv(index=True)
        st.download_button(
            label='Download CLV Analysis',
            data=csv_clv,
            file_name='customer_lifetime_value.csv',
            mime='text/csv'
        )
    
    with col3:
        csv_clusters = cluster_summary.to_csv(index=False)
        st.download_button(
            label='Download Cluster Summary',
            data=csv_clusters,
            file_name='cluster_summary.csv',
            mime='text/csv'
        )

else:
    st.warning('⚠️ Please upload all three required CSV files or ensure they exist in the project directory:')
    st.markdown("""
    - List-of-Orders.csv
    - Order-Details.csv
    - Sales-target.csv
    """)