import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

def plot_customer_segments(rfm):
    """
    Create pie chart for customer segments
    """

    segment_counts = rfm['Customer_Segment'].value_counts()

    fig = px.pie(
        values = segment_counts.values,
        names = segment_counts.index,
        title = 'Customer Segmentation Distribution',
        hole = 0.3
    )

    fig.update_traces(textposition = 'inside', textinfo = 'percent+label')

    return fig

def plot_cluster_distribution(rfm):
    """
    Create pie chart for cluster distribution
    """
    cluster_counts = rfm['Cluster'].value_counts().sort_index()

    fig = px.pie(
        values = cluster_counts.values,
        names = [f'Cluster {i}' for i in cluster_counts.index],
        title = 'Customer Cluster Distribution',
        hole = 0.3
    )
    fig.update_traces(textposition = 'inside', textinfo = 'percent+label')

    return fig

def plot_monthly_revenue(monthly_revenue):
    """
    Plot monthly revenue and profit trends
    """

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x = monthly_revenue['MonthYear'],
        y = monthly_revenue['Revenue'],
        name = 'Revenue',
        mode = 'lines+markers',
        line = dict(color = '#2E86DE', width = 3)
    ))

    fig.update_layout(
        title = 'Monthly Revenue add Profit Trends',
        xaxis_title = 'Month',
        yaxis_title = 'Amount',
        hovermode = 'x unified',
        xaxis_tickangle = -45
    )

    return fig

def plot_category_performance(category_perf):
    """
    Plot category performance
    """

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name = 'Revenue',
        x = category_perf['Category'],
        y = category_perf['Revenue'],
        marker_color = '#5F27CD'
    ))

    fig.add_trace(go.Bar(
        name = 'Profit',
        x = category_perf['Category'],
        y = category_perf['Profit'],
        marker_color = '#00D2D3'
    ))

    fig.update_layout(
        title = 'Category Performance: Revenue vs Profit',
        xaxis_title = 'Category',
        yaxis_title = 'Amount',
        barmode = 'group'
    )

    return fig

def plot_top_products(top_products):
    """
    Plot top products bt revenue
    """
    fig = px.bar(
        top_products.reset_index(),
        x = 'Amount',
        y = 'Sub-Category',
        orientation = 'h',
        title = 'Top 10 Products by Revenue',
        labels = {'Amount': 'Revenue', 'Sub-Category': 'Products'},
        color = 'Amount',
        color_continuous_scale = 'Blues'
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})

    return fig

def plot_state_performance(state_stats):
    """
    Plot top states by revenue
    """
    top_states = state_stats.head(10)

    fig = px.bar(
        top_states,
        x = 'State',
        y = 'Revenue',
        title = 'Top 10 States by Revenue',
        color = 'Profit',
        color_continuous_scale='RdYlGn',
        labels = {'Revenue': 'Total Revenue', 'State': 'State'}
    )
    fig.update_layout(xaxis_tickangle = -45)

    return fig

def plot_sales_vs_target(comparison):
    """
    Plot sales vs target comparison
    """
    fig = go.Figure()

    for category in comparison['Category'].unique():
        cat_data = comparison[comparison['Category'] == category]

        fig.add_trace(go.Scatter(
            x = cat_data['MonthYear'],
            y = cat_data['Target'],
            name = f'{category} Target',
            mode = 'lines',
            line = dict(dash='dash')
        ))

        fig.add_trace(go.Scatter(
            x = cat_data['MonthYear'],
            y = cat_data['ActualSales'],
            name = f'{category} Actual',
            mode = 'lines+markers'
        ))

        fig.update_layout(
            title = 'Sales Performance vs Targets',
            xaxis_title = 'Month',
            yaxis_title = 'Sales Amount',
            hovermode = 'x unified',
            xaxis_tickangle = -45
        )

        return fig
    
def plot_cluster_characteristics(cluster_summary):
    """
    Plot cluster characteristics
    """
    fig = go.Figure()

    fig.add_trace(go.Bar(
        name = 'Recency Score',
        x = cluster_summary['Cluster'],
        y = cluster_summary['R_Score'],
        marker_color = '#EE5A6F'
    ))

    fig.add_trace(go.Bar(
        name = 'Frequency Score',
        x = cluster_summary['Cluster'],
        y = cluster_summary['F_Score'],
        marker_color = '#4834D4'
    ))

    fig.add_trace(go.Bar(
        name = 'Monetary Score',
        x = cluster_summary['Cluster'],
        y = cluster_summary['M_Score'],
        marker_color = '#26DE81'
    ))

    fig.update_layout(
        title = 'Average RFM SCores by Cluster',
        xaxis_title = 'Cluster',
        yaxis_title = 'Average Score',
        barmode = 'group'
    )

    return fig

def plot_elbow_curve(inertia):
    """
    Plot elbow curve for optimal cluster
    """
    fig = px.line(
        x = range(2, len(inertia) + 2),
        y = inertia,
        markers= True,
        title = 'Elbow Curve for Optimal Number of Clusters',
        labels = {'x': 'Number of Clusters', 'y': 'Inertia'}
    )
    fig.update_traces(line_color = '#F79F1F', marker = dict(size = 10))

    return fig