import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os, warnings
warnings.filterwarnings('ignore')

# ── Load & Prepare ─────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, '..', 'data', 'online_retail.csv'), parse_dates=['InvoiceDate'])
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)].dropna(subset=['CustomerID'])
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)
rfm = df.groupby('CustomerID').agg(
    Recency=('InvoiceDate', lambda x: (snapshot - x.max()).days),
    Frequency=('InvoiceNo', 'nunique'),
    Monetary=('TotalPrice', 'sum')
).reset_index()
rfm['R_Score'] = pd.qcut(rfm['Recency'], 4, labels=[4,3,2,1]).astype(int)
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
rfm['M_Score'] = pd.qcut(rfm['Monetary'].rank(method='first'), 4, labels=[1,2,3,4]).astype(int)
rfm['RFM_Score'] = rfm['R_Score'] + rfm['F_Score'] + rfm['M_Score']
rfm['Churn'] = (rfm['Recency'] > 180).astype(int)

def segment(row):
    s = row['RFM_Score']
    if s >= 10: return 'Champion'
    elif s >= 7: return 'Loyal'
    elif s >= 5: return 'At Risk'
    else: return 'Lost'
rfm['Segment'] = rfm.apply(segment, axis=1)

# Churn model
X = rfm[['Recency','Frequency','Monetary','RFM_Score']]
y = rfm['Churn']
sc = StandardScaler()
model = LogisticRegression(random_state=42)
model.fit(sc.fit_transform(X), y)
rfm['Churn_Prob'] = model.predict_proba(sc.transform(X))[:,1]

# ── Theme ──────────────────────────────────────────────────
BG, CARD, BORDER = '#0f0f1a', '#1a1a2e', '#2a2a4a'
TEXT, ACCENT = '#e0e0ff', '#7b68ee'
GREEN, RED, YELLOW = '#00d4aa', '#ff6b6b', '#ffd166'
PALETTE = [ACCENT, GREEN, RED, YELLOW, '#06d6a0', '#118ab2']
SEG_COLORS = {'Champion': GREEN, 'Loyal': ACCENT, 'At Risk': YELLOW, 'Lost': RED}

LAYOUT = dict(paper_bgcolor=BG, plot_bgcolor=CARD,
              font=dict(color=TEXT, family='Arial'),
              margin=dict(t=50, b=40, l=50, r=20),
              xaxis=dict(gridcolor=BORDER, zeroline=False),
              yaxis=dict(gridcolor=BORDER, zeroline=False))

# ── App ────────────────────────────────────────────────────
app = Dash(__name__)
app.title = "E-Commerce Customer Dashboard"

def kpi_card(title, value, color):
    return html.Div([
        html.P(title, style={'color':'#aaaacc','fontSize':'11px','margin':'0','textTransform':'uppercase'}),
        html.H3(value, style={'color':color,'margin':'6px 0 0 0','fontSize':'22px'}),
        html.Div(style={'height':'3px','background':color,'marginTop':'8px','borderRadius':'2px'})
    ], style={'background':CARD,'border':f'1px solid {color}44','borderRadius':'10px',
              'padding':'14px 18px','flex':'1','minWidth':'130px'})

app.layout = html.Div(style={'backgroundColor':BG,'minHeight':'100vh',
                              'fontFamily':'Arial','color':TEXT,'padding':'20px'}, children=[
    html.H1("E-Commerce Customer Behaviour Dashboard",
            style={'color':ACCENT,'textAlign':'center','marginBottom':'4px'}),
    html.P("RFM Segmentation | Churn Prediction | Product Analytics",
           style={'color':'#aaaacc','textAlign':'center','marginBottom':'20px'}),

    # Filter
    html.Div([
        html.Div([
            html.Label("Customer Segment", style={'color':'#aaaacc','fontSize':'12px'}),
            dcc.Dropdown(id='seg-filter',
                options=[{'label':'All Segments','value':'All'}] +
                        [{'label':s,'value':s} for s in ['Champion','Loyal','At Risk','Lost']],
                value='All', clearable=False,
                style={'backgroundColor':CARD,'color':'#000'})
        ], style={'flex':'1','minWidth':'180px'}),
        html.Div([
            html.Label("Country", style={'color':'#aaaacc','fontSize':'12px'}),
            dcc.Dropdown(id='country-filter',
                options=[{'label':'All Countries','value':'All'}] +
                        [{'label':c,'value':c} for c in sorted(df['Country'].unique())],
                value='All', clearable=False,
                style={'backgroundColor':CARD,'color':'#000'})
        ], style={'flex':'1','minWidth':'160px'}),
    ], style={'display':'flex','gap':'16px','marginBottom':'20px',
              'background':CARD,'padding':'16px','borderRadius':'10px'}),

    # KPIs
    html.Div(id='kpis', style={'display':'flex','gap':'12px','marginBottom':'20px','flexWrap':'wrap'}),

    # Row 1
    html.Div([
        html.Div(dcc.Graph(id='seg-donut'),
                 style={'flex':'1','background':CARD,'borderRadius':'10px','padding':'8px'}),
        html.Div(dcc.Graph(id='rfm-scatter'),
                 style={'flex':'2','background':CARD,'borderRadius':'10px','padding':'8px'}),
    ], style={'display':'flex','gap':'16px','marginBottom':'16px'}),

    # Row 2
    html.Div([
        html.Div(dcc.Graph(id='churn-bar'),
                 style={'flex':'1','background':CARD,'borderRadius':'10px','padding':'8px'}),
        html.Div(dcc.Graph(id='top-products'),
                 style={'flex':'1','background':CARD,'borderRadius':'10px','padding':'8px'}),
    ], style={'display':'flex','gap':'16px','marginBottom':'16px'}),

    # Row 3
    html.Div([
        html.Div(dcc.Graph(id='country-chart'),
                 style={'flex':'1','background':CARD,'borderRadius':'10px','padding':'8px'}),
        html.Div(dcc.Graph(id='monthly-trend'),
                 style={'flex':'2','background':CARD,'borderRadius':'10px','padding':'8px'}),
    ], style={'display':'flex','gap':'16px','marginBottom':'16px'}),

    html.P("E-Commerce Customer Behaviour | Portfolio Project | Python Plotly Dash",
           style={'color':'#555577','textAlign':'center','fontSize':'11px'})
])

def get_rfm(seg, country):
    r = rfm.copy()
    if seg != 'All': r = r[r['Segment'] == seg]
    if country != 'All':
        custs = df[df['Country'] == country]['CustomerID'].unique()
        r = r[r['CustomerID'].isin(custs)]
    return r

def get_df(seg, country):
    d = df.copy()
    if seg != 'All':
        custs = rfm[rfm['Segment'] == seg]['CustomerID'].unique()
        d = d[d['CustomerID'].isin(custs)]
    if country != 'All': d = d[d['Country'] == country]
    return d

@app.callback(Output('kpis','children'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def update_kpis(seg, country):
    r = get_rfm(seg, country)
    d = get_df(seg, country)
    total_rev = d['TotalPrice'].sum()
    churn_rate = r['Churn'].mean() * 100
    avg_orders = r['Frequency'].mean()
    champions = (r['Segment'] == 'Champion').sum()
    at_risk = (r['Segment'] == 'At Risk').sum()
    return [
        kpi_card('Total Customers', f"{len(r):,}", ACCENT),
        kpi_card('Total Revenue', f"Rs {total_rev/1e3:.1f}K", GREEN),
        kpi_card('Churn Rate', f"{churn_rate:.1f}%", RED if churn_rate > 40 else YELLOW),
        kpi_card('Champions', f"{champions:,}", GREEN),
        kpi_card('At Risk', f"{at_risk:,}", RED),
        kpi_card('Avg Orders/Customer', f"{avg_orders:.1f}", YELLOW),
    ]

@app.callback(Output('seg-donut','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def seg_donut(seg, country):
    r = get_rfm(seg, country)
    counts = r['Segment'].value_counts().reset_index()
    counts.columns = ['Segment','Count']
    colors = [SEG_COLORS.get(s, ACCENT) for s in counts['Segment']]
    fig = go.Figure(go.Pie(labels=counts['Segment'], values=counts['Count'],
        hole=0.55, marker=dict(colors=colors, line=dict(color=BG, width=3)),
        textfont=dict(color='white')))
    fig.update_layout(**LAYOUT, title='Customer Segments',
        annotations=[dict(text='RFM', x=0.5, y=0.5, font_size=14, showarrow=False, font_color=TEXT)])
    return fig

@app.callback(Output('rfm-scatter','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def rfm_scatter(seg, country):
    r = get_rfm(seg, country)
    fig = px.scatter(r, x='Frequency', y='Monetary', color='Segment',
                     color_discrete_map=SEG_COLORS,
                     hover_data=['CustomerID','Recency'],
                     title='RFM Scatter: Frequency vs Monetary',
                     opacity=0.7)
    fig.update_traces(marker=dict(size=7))
    fig.update_layout(**LAYOUT)
    return fig

@app.callback(Output('churn-bar','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def churn_bar(seg, country):
    r = get_rfm(seg, country)
    churn_seg = r.groupby('Segment')['Churn'].mean().reset_index()
    churn_seg.columns = ['Segment','Churn Rate']
    churn_seg['Churn Rate'] = (churn_seg['Churn Rate'] * 100).round(1)
    churn_seg['color'] = churn_seg['Churn Rate'].apply(lambda x: RED if x > 50 else YELLOW if x > 30 else GREEN)
    fig = go.Figure(go.Bar(
        x=churn_seg['Segment'], y=churn_seg['Churn Rate'],
        marker_color=churn_seg['color'],
        text=[f"{v:.1f}%" for v in churn_seg['Churn Rate']],
        textposition='outside', textfont=dict(color='white')))
    fig.add_hline(y=50, line_dash='dash', line_color='white', opacity=0.4)
    fig.update_layout(**LAYOUT, title='Churn Rate by Segment (%)',
                      yaxis=dict(title='Churn Rate %', gridcolor=BORDER, zeroline=False))
    return fig

@app.callback(Output('top-products','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def top_prods(seg, country):
    d = get_df(seg, country)
    top = d.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).head(10)
    top = top.sort_values(ascending=True).reset_index()
    top.columns = ['Product','Revenue']
    fig = px.bar(top, x='Revenue', y='Product', orientation='h',
                 title='Top 10 Products by Revenue',
                 color='Revenue', color_continuous_scale=[ACCENT, GREEN],
                 text=top['Revenue'].apply(lambda v: f'Rs {v:.0f}'))
    fig.update_traces(textposition='inside', textfont_color='white')
    fig.update_layout(**LAYOUT, coloraxis_showscale=False)
    return fig

@app.callback(Output('country-chart','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def country_chart(seg, country):
    d = get_df(seg, country)
    c = d.groupby('Country')['TotalPrice'].sum().sort_values(ascending=True).reset_index()
    c.columns = ['Country','Revenue']
    fig = px.bar(c, x='Revenue', y='Country', orientation='h',
                 title='Revenue by Country',
                 color='Revenue', color_continuous_scale=[ACCENT, GREEN],
                 text=c['Revenue'].apply(lambda v: f'Rs {v/1e3:.0f}K'))
    fig.update_traces(textposition='inside', textfont_color='white')
    fig.update_layout(**LAYOUT, coloraxis_showscale=False)
    return fig

@app.callback(Output('monthly-trend','figure'),
              [Input('seg-filter','value'), Input('country-filter','value')])
def monthly(seg, country):
    d = get_df(seg, country)
    d['Month'] = d['InvoiceDate'].dt.strftime('%Y-%m')
    m = d.groupby('Month').agg({'TotalPrice':'sum','InvoiceNo':'nunique'}).reset_index()
    m.columns = ['Month','Revenue','Orders']
    m = m.sort_values('Month')
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m['Month'], y=m['Revenue'],
        fill='tozeroy', fillcolor='rgba(123,104,238,0.2)',
        line=dict(color=ACCENT, width=2), name='Revenue', mode='lines+markers'))
    fig.add_trace(go.Bar(x=m['Month'], y=m['Orders'],
        marker_color=GREEN, opacity=0.6, name='Orders', yaxis='y2'))
    fig.update_layout(**LAYOUT, title='Monthly Revenue & Orders',
        yaxis=dict(title='Revenue', gridcolor=BORDER, zeroline=False),
        yaxis2=dict(title='Orders', overlaying='y', side='right', showgrid=False),
        legend=dict(orientation='h', bgcolor='rgba(0,0,0,0)'),
        hovermode='x unified')
    return fig

if __name__ == '__main__':
    print("\n" + "="*45)
    print("  Dashboard: http://127.0.0.1:8050")
    print("="*45 + "\n")
    app.run(debug=False, port=8050)
