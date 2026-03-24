import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime, timedelta

# --- SEITEN-KONFIGURATION ---
st.set_page_config(page_title="AI Pro Trader v1.0", layout="wide")
st.title("?? AI Trading Analyzer & Charting System")
st.sidebar.header("Einstellungen")

# Liste der Assets (Aktien, Krypto, Devisen)
TICKER_LIST = [
    'BTC-USD', 'ETH-USD', 'SOL-USD', 'AAPL', 'TSLA', 'NVDA', 'MSFT', 
    'AMZN', 'GOOGL', 'META', 'AMD', 'GC=F', 'EURUSD=X', 'NFLX'
]

# --- KI & ANALYSE FUNKTIONEN ---

@st.cache_data(ttl=3600) # Cache für 1 Stunde, um API-Limits zu schonen
def load_data(ticker):
    df = yf.download(ticker, period="2y", interval="1d")
    return df

def apply_indicators(df):
    # Technische Analyse Indikatoren
    df.ta.rsi(length=14, append=True)
    df.ta.macd(append=True)
    df.ta.sma(length=20, append=True)
    df.ta.sma(length=50, append=True)
    df.ta.bbands(length=20, append=True)
    return df.dropna()

def train_self_improving_model(df):
    """
    KI-Teil: Das Modell lernt, ob die aktuellen Indikatoren 
    historisch gesehen zu einem Kursanstieg am nächsten Tag geführt haben.
    """
    df = df.copy()
    # Zielvariable: Preis morgen höher als heute?
    df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # Features für die KI
    features = ['RSI_14', 'MACD_12_26_9', 'MACDs_12_26_9', 'SMA_20', 'SMA_50']
    X = df[features][:-1] # Alle Tage außer den letzten
    y = df['Target'][:-1]
    
    # Modell Training
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Vorhersage für heute
    last_features = df[features].tail(1)
    prediction_prob = model.predict_proba(last_features)[0][1] # Wahrscheinlichkeit für Anstieg
    return round(prediction_prob * 100, 2)

# --- HAUPT-LOGIK ---

st.write(f"Update: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

results = []

with st.spinner('KI analysiert Märkte und lernt aus Historie...'):
    for ticker in TICKER_LIST:
        try:
            data = load_data(ticker)
            data = apply_indicators(data)
            score = train_self_improving_model(data)
            
            results.append({
                'Ticker': ticker,
                'KI-Chance': score,
                'Preis': data['Close'].iloc[-1],
                'RSI': data['RSI_14'].iloc[-1],
                'Data': data
            })
        except Exception as e:
            continue

# Ranking erstellen
ranking_df = pd.DataFrame(results).sort_values(by='KI-Chance', ascending=False)

# --- DISPLAY TOP 5 ---
st.header("?? Top 5 Analyse-Favoriten")
top_5 = ranking_df.head(5)

cols = st.columns(5)
for i, (index, row) in enumerate(top_5.iterrows()):
    with cols[i]:
        st.metric(label=row['Ticker'], value=f"{row['Preis']:.2f}", delta=f"{row['KI-Chance']}% KI-Score")
        st.write(f"RSI: {row['RSI']:.1f}")
        if row['KI-Chance'] > 60:
            st.success("Starkes Kauf-Signal")
        elif row['KI-Chance'] < 40:
            st.error("Verkaufs-Signal")
        else:
            st.warning("Neutral")

# --- CHART ANALYSE BEREICH ---
st.divider()
st.header("?? Interaktive Chart-Analyse")

search_ticker = st.text_input("Suchen (z.B. BTC-USD, TSLA, Gold: GC=F)", top_5.iloc[0]['Ticker'])

if search_ticker:
    try:
        plot_data = load_data(search_ticker)
        plot_data = apply_indicators(plot_data)
        
        # Plotly Candlestick Chart
        fig = go.Figure()
        
        # Kerzen
        fig.add_trace(go.Candlestick(
            x=plot_data.index,
            open=plot_data['Open'],
            high=plot_data['High'],
            low=plot_data['Low'],
            close=plot_data['Close'],
            name="Marktpreis"
        ))
        
        # Gleitende Durchschnitte
        fig.add_trace(go.Scatter(x=plot_data.index, y=plot_data['SMA_20'], line=dict(color='yellow', width=1), name="SMA 20"))
        fig.add_trace(go.Scatter(x=plot_data.index, y=plot_data['SMA_50'], line=dict(color='blue', width=1), name="SMA 50"))

        fig.update_layout(
            height=600,
            title=f"Echtzeit-Analyse: {search_ticker}",
            yaxis_title="Preis",
            template="plotly_dark",
            xaxis_rangeslider_visible=False
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Detail-Evaluation
        st.subheader(f"Detaillierte Evaluation für {search_ticker}")
        col_a, col_b = st.columns(2)
        with col_a:
            st.write("**Technische Indikatoren:**")
            st.write(f"- RSI (14): {plot_data['RSI_14'].iloc[-1]:.2f}")
            st.write(f"- MACD: {plot_data['MACD_12_26_9'].iloc[-1]:.2f}")
        with col_b:
            prob = train_self_improving_model(plot_data)
            st.write(f"**KI-Prognose:** {prob}% Wahrscheinlichkeit für Kursanstieg.")
            st.info("Die KI hat dieses Ergebnis durch Vergleich von über 500 vergangenen Tagen für dieses spezifische Asset berechnet.")

    except Exception as e:
        st.error(f"Fehler beim Laden des Charts: {e}")

# Footer
st.sidebar.info("Dieses System nutzt Machine Learning (Random Forest), um technische Muster zu erkennen. Keine Anlageberatung!")