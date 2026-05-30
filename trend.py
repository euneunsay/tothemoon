import os
import streamlit as st
import pandas as pd
import yfinance as yf
import ta
import anthropic

# =========================
# Page Config
# =========================

st.set_page_config(
    page_title="US Stock Scanner",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 US Stock Momentum Scanner")

# =========================
# Stock List
# =========================

tickers = [
    "NVDA", "TSLA", "PLTR", "AMD", "META", "AMZN",
    "AAPL", "MSFT", "GOOGL", "SOUN", "QBTS",
    "IONQ", "RGTI", "RKLB", "ASTS", "SMCI",
    "COIN", "MARA", "SOFI", "HIMS"
]

# =========================
# Helper: ATR Calculation
# =========================

def calc_atr(high, low, close, window=14):
    tr_list = []
    for i in range(1, len(close)):
        tr = max(
            high.iloc[i] - low.iloc[i],
            abs(high.iloc[i] - close.iloc[i - 1]),
            abs(low.iloc[i] - close.iloc[i - 1])
        )
        tr_list.append(tr)
    tr_series = pd.Series(tr_list)
    atr_val = tr_series.ewm(span=window, adjust=False).mean().iloc[-1]
    return float(atr_val)

# =========================
# Helper: AI Remark via Claude
# =========================

def get_ai_remark(client, row):
    prompt = f"""คุณเป็น analyst หุ้น US ที่เชี่ยวชาญ Technical Analysis
วิเคราะห์หุ้นต่อไปนี้แบบกระชับใน 1-2 ประโยคภาษาไทย:

ข้อมูล:
- Ticker: {row['Ticker']}
- ราคาปัจจุบัน: ${row['Price']}
- เปลี่ยนแปลงวันนี้: {row['%Change']}%
- RSI (14): {row['RSI']}
- Volume Ratio vs เฉลี่ย 20 วัน: {row['Vol Ratio']}x
- EMA 20: ${row['EMA20']}
- EMA 50: ${row['EMA50']}
- ATR (14): ${row['ATR']}
- จุดเข้า: ${row['Entry']}
- เป้าหมาย: ${row['Target']}
- Stop Loss: ${row['Stop']}
- Risk/Reward: {row['R:R']}x
- สัญญาณ: {row['Signal']}

ให้บทวิเคราะห์สั้นๆ ว่าหุ้นตัวนี้มีแนวโน้มอย่างไร น่าสนใจในจุดไหน และควรระวังอะไร
ตอบเป็นประโยคสั้นๆ ไม่เกิน 2 ประโยค ไม่ต้องมีหัวข้อหรือ bullet points"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    return message.content[0].text.strip()

# =========================
# Scan Stocks
# =========================

results = []

with st.spinner("กำลังสแกนหุ้น..."):
    for ticker in tickers:
        try:
            df = yf.download(
                ticker,
                period="3mo",
                auto_adjust=True,
                progress=False
            )

            if len(df) < 52:
                continue

            close  = df["Close"].squeeze()
            high   = df["High"].squeeze()
            low    = df["Low"].squeeze()
            volume = df["Volume"].squeeze()

            ema20 = ta.trend.ema_indicator(close, window=20)
            ema50 = ta.trend.ema_indicator(close, window=50)
            rsi   = ta.momentum.rsi(close, window=14)

            last_close = float(close.iloc[-1])
            last_ema20 = float(ema20.iloc[-1])
            last_ema50 = float(ema50.iloc[-1])
            last_rsi   = float(rsi.iloc[-1])

            atr_val  = calc_atr(high, low, close, window=14)
            avg_vol  = volume.tail(20).mean()
            vol_ratio = float(volume.iloc[-1] / avg_vol)

            pct_chg = (
                (close.iloc[-1] - close.iloc[-2])
                / close.iloc[-2]
            ) * 100

            recent_high = float(close.tail(20).max())

            # --- Signal ---
            signal = "Neutral"
            if (
                last_close > last_ema20
                and last_ema20 > last_ema50
                and last_rsi > 60
                and vol_ratio > 1.5
            ):
                signal = "🚀 Momentum"

            if last_close >= recent_high and vol_ratio > 2:
                signal = "🔥 Breakout"

            # --- Entry / Target / Stop ---
            if signal == "🔥 Breakout":
                entry  = recent_high * 1.001
                stop   = recent_high - atr_val * 1.5
                risk   = entry - stop
                target = entry + risk * 2.5

            elif signal == "🚀 Momentum":
                entry  = last_ema20
                stop   = last_ema20 - atr_val * 1.5
                risk   = entry - stop
                target = entry + risk * 2.0

            else:
                entry  = last_close
                stop   = last_close - atr_val * 2.0
                risk   = entry - stop
                target = entry + risk * 1.5

            rr = (target - entry) / risk if risk > 0 else 0

            results.append({
                "Ticker":    ticker,
                "Price":     round(last_close, 2),
                "%Change":   round(float(pct_chg), 2),
                "RSI":       round(last_rsi, 1),
                "Vol Ratio": round(vol_ratio, 2),
                "EMA20":     round(last_ema20, 2),
                "EMA50":     round(last_ema50, 2),
                "ATR":       round(atr_val, 2),
                "Entry":     round(entry, 2),
                "Target":    round(target, 2),
                "Stop":      round(stop, 2),
                "R:R":       round(rr, 2),
                "Signal":    signal,
                "Remark":    ""
            })

        except Exception as e:
            st.warning(f"⚠️ Error {ticker}: {e}")

# =========================
# Result DataFrame
# =========================

result_df = pd.DataFrame(results)

# =========================
# AI Remarks
# =========================

if not result_df.empty:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        st.warning(
            "⚠️ ไม่พบ ANTHROPIC_API_KEY ใน secrets — "
            "ข้ามการสร้าง AI Remark (เพิ่มใน .streamlit/secrets.toml)"
        )
    else:
        client = anthropic.Anthropic(api_key=api_key)
        remark_bar = st.progress(0, text="กำลังสร้าง AI บทวิเคราะห์...")

        for i, row in result_df.iterrows():
            try:
                result_df.at[i, "Remark"] = get_ai_remark(client, row)
            except Exception as e:
                result_df.at[i, "Remark"] = f"(ไม่สามารถสร้างได้: {e})"
            remark_bar.progress(
                (list(result_df.index).index(i) + 1) / len(result_df),
                text=f"วิเคราะห์ {row['Ticker']}..."
            )

        remark_bar.empty()

# =========================
# Display Results
# =========================

if not result_df.empty:

    result_df = result_df.sort_values(
        by=["Vol Ratio", "%Change"],
        ascending=False
    )

    # --- Summary Metrics ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("หุ้นทั้งหมด", len(result_df))
    col2.metric("🚀 Momentum", len(result_df[result_df["Signal"] == "🚀 Momentum"]))
    col3.metric("🔥 Breakout",  len(result_df[result_df["Signal"] == "🔥 Breakout"]))
    col4.metric("RSI เฉลี่ย",   round(result_df["RSI"].mean(), 1))

    st.divider()

    # --- Display columns ---
    display_cols = [
        "Ticker", "Price", "%Change", "RSI", "Vol Ratio",
        "Entry", "Target", "Stop", "R:R", "Signal", "Remark"
    ]

    # --- All Stocks ---
    st.subheader("📊 หุ้นทั้งหมด")

    st.dataframe(
        result_df[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Ticker":    st.column_config.TextColumn("Ticker", width=70),
            "Price":     st.column_config.NumberColumn("Price ($)", format="$%.2f"),
            "%Change":   st.column_config.NumberColumn("%Change", format="%.2f%%"),
            "RSI":       st.column_config.ProgressColumn("RSI", min_value=0, max_value=100, format="%.1f"),
            "Vol Ratio": st.column_config.NumberColumn("Vol Ratio", format="%.2fx"),
            "Entry":     st.column_config.NumberColumn("Entry ($)", format="$%.2f"),
            "Target":    st.column_config.NumberColumn("Target ($)", format="$%.2f"),
            "Stop":      st.column_config.NumberColumn("Stop ($)", format="$%.2f"),
            "R:R":       st.column_config.NumberColumn("R:R", format="%.2fx"),
            "Signal":    st.column_config.TextColumn("Signal", width=110),
            "Remark":    st.column_config.TextColumn("AI Remark", width=350),
        }
    )

    # --- Hot Stocks ---
    st.subheader("🔥 Hot Stocks (Momentum & Breakout)")

    hot_df = result_df[result_df["Signal"] != "Neutral"]

    if not hot_df.empty:
        st.dataframe(
            hot_df[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Ticker":    st.column_config.TextColumn("Ticker", width=70),
                "Price":     st.column_config.NumberColumn("Price ($)", format="$%.2f"),
                "%Change":   st.column_config.NumberColumn("%Change", format="%.2f%%"),
                "RSI":       st.column_config.ProgressColumn("RSI", min_value=0, max_value=100, format="%.1f"),
                "Vol Ratio": st.column_config.NumberColumn("Vol Ratio", format="%.2fx"),
                "Entry":     st.column_config.NumberColumn("Entry ($)", format="$%.2f"),
                "Target":    st.column_config.NumberColumn("Target ($)", format="$%.2f"),
                "Stop":      st.column_config.NumberColumn("Stop ($)", format="$%.2f"),
                "R:R":       st.column_config.NumberColumn("R:R", format="%.2fx"),
                "Signal":    st.column_config.TextColumn("Signal", width=110),
                "Remark":    st.column_config.TextColumn("AI Remark", width=350),
            }
        )

        # --- Detail Cards for Hot Stocks ---
        st.subheader("📋 รายละเอียดจุดเข้า-ออก (Hot Stocks)")
        for _, row in hot_df.iterrows():
            with st.expander(f"{row['Signal']}  {row['Ticker']}  —  ${row['Price']}"):
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("จุดเข้า (Entry)",    f"${row['Entry']}")
                c2.metric("เป้าหมาย (Target)", f"${row['Target']}")
                c3.metric("Stop Loss",          f"${row['Stop']}")
                c4.metric("Risk/Reward",        f"{row['R:R']}x")

                c5, c6, c7, c8 = st.columns(4)
                c5.metric("RSI",       row['RSI'])
                c6.metric("Vol Ratio", f"{row['Vol Ratio']}x")
                c7.metric("EMA 20",    f"${row['EMA20']}")
                c8.metric("EMA 50",    f"${row['EMA50']}")

                if row['Remark']:
                    st.info(f"🤖 **AI Remark:** {row['Remark']}")
    else:
        st.info("ไม่พบ Hot Stocks ในตอนนี้")

else:
    st.warning("ไม่พบข้อมูล")

# =========================
# Footer
# =========================

st.divider()
st.caption(
    "⚠️ ข้อมูลนี้ใช้เพื่อการศึกษาเท่านั้น ไม่ใช่คำแนะนำการลงทุน "
    "การลงทุนมีความเสี่ยง ผู้ลงทุนควรศึกษาข้อมูลก่อนตัดสินใจ"
)