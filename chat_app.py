import streamlit as st
import yfinance as yf
import pandas as pd
from openai import OpenAI
from datetime import datetime, timedelta

# 제지 관련 회사 5개 (한솔제지 포함)
PAPER_COMPANIES = {
    "한솔제지": "213500.KS",
    "무림페이퍼": "009580.KS",
    "아세아제지": "002310.KS",
    "신풍제지": "002870.KS",
    "깨끗한나라": "004540.KS",
}

@st.cache_data(ttl=3600)
def load_stock_data(period="1y"):
    tickers = list(PAPER_COMPANIES.values())
    data = {}
    info_data = {}

    for name, ticker in PAPER_COMPANIES.items():
        try:
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)
            if not hist.empty:
                data[name] = hist[["Open", "High", "Low", "Close", "Volume"]]
            info = stock.info
            info_data[name] = {
                "종목코드": ticker,
                "현재가": info.get("currentPrice") or info.get("regularMarketPrice", "N/A"),
                "시가총액": info.get("marketCap", "N/A"),
                "PER": info.get("trailingPE", "N/A"),
                "PBR": info.get("priceToBook", "N/A"),
                "52주 최고": info.get("fiftyTwoWeekHigh", "N/A"),
                "52주 최저": info.get("fiftyTwoWeekLow", "N/A"),
                "배당수익률": info.get("dividendYield", "N/A"),
            }
        except Exception as e:
            info_data[name] = {"오류": str(e)}

    return data, info_data


def build_context(stock_data, info_data):
    """주식 데이터를 LLM 컨텍스트 문자열로 변환"""
    lines = ["[제지 관련 주요 기업 주식 데이터 요약]\n"]

    for name, info in info_data.items():
        lines.append(f"■ {name} ({info.get('종목코드', '')})")
        for k, v in info.items():
            if k == "종목코드":
                continue
            if isinstance(v, float):
                lines.append(f"  - {k}: {v:,.2f}")
            elif isinstance(v, int):
                lines.append(f"  - {k}: {v:,}")
            else:
                lines.append(f"  - {k}: {v}")

        if name in stock_data and not stock_data[name].empty:
            df = stock_data[name]
            latest = df.iloc[-1]
            month_ago = df.iloc[-22] if len(df) >= 22 else df.iloc[0]
            change_pct = ((latest["Close"] - month_ago["Close"]) / month_ago["Close"] * 100)
            lines.append(f"  - 최근 종가: {latest['Close']:,.0f}원")
            lines.append(f"  - 1개월 등락률: {change_pct:+.2f}%")
            lines.append(f"  - 최근 거래량: {int(latest['Volume']):,}주")
        lines.append("")

    return "\n".join(lines)


def get_ai_response(client, messages, context):
    system_prompt = f"""당신은 제지 산업 전문 주식 분석 어시스턴트입니다.
아래 실시간으로 수집한 주식 데이터를 바탕으로 사용자 질문에 답변하세요.
데이터에 없는 내용은 솔직하게 모른다고 하고, 투자 권유는 하지 마세요.

{context}
"""
    api_messages = [{"role": "system", "content": system_prompt}] + messages

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=api_messages,
        temperature=0.7,
        max_tokens=1024,
    )
    return response.choices[0].message.content


# ─── 페이지 설정 ───────────────────────────────────────────────
st.set_page_config(
    page_title="제지 산업 주식 챗봇",
    page_icon="📄",
    layout="wide",
)

st.title("📄 제지 산업 주식 분석 챗봇")
st.caption("한솔제지 외 4개 제지 관련 기업 데이터 기반 AI 분석")

# ─── 사이드바 ──────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ 설정")

    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="OpenAI API 키를 입력하세요. 키는 저장되지 않습니다.",
    )

    period_options = {"1개월": "1mo", "3개월": "3mo", "6개월": "6mo", "1년": "1y", "2년": "2y"}
    selected_period_label = st.selectbox("데이터 기간", list(period_options.keys()), index=3)
    selected_period = period_options[selected_period_label]

    if st.button("🔄 데이터 새로고침", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.markdown("**분석 대상 기업**")
    for name, ticker in PAPER_COMPANIES.items():
        st.markdown(f"- {name} `{ticker}`")

# ─── 데이터 로드 ───────────────────────────────────────────────
with st.spinner("주식 데이터를 불러오는 중..."):
    stock_data, info_data = load_stock_data(selected_period)

context_str = build_context(stock_data, info_data)

# ─── 주가 개요 탭 / 챗봇 탭 ────────────────────────────────────
tab1, tab2 = st.tabs(["📊 주가 현황", "💬 AI 챗봇"])

with tab1:
    st.subheader("주요 지표")
    cols = st.columns(len(PAPER_COMPANIES))
    for col, (name, info) in zip(cols, info_data.items()):
        with col:
            price = info.get("현재가", "N/A")
            price_str = f"{price:,.0f}원" if isinstance(price, (int, float)) else str(price)
            st.metric(label=name, value=price_str)

    st.divider()
    st.subheader("종가 추이 비교")

    price_df = pd.DataFrame(
        {name: df["Close"] for name, df in stock_data.items() if not df.empty}
    )
    if not price_df.empty:
        # 정규화 (첫날 = 100 기준)
        normalized = price_df.div(price_df.iloc[0]) * 100
        st.line_chart(normalized, height=400)
        st.caption("※ 첫 거래일 종가를 100으로 정규화한 상대 수익률 차트입니다.")

    st.divider()
    st.subheader("상세 지표 테이블")
    rows = []
    for name, info in info_data.items():
        row = {"기업명": name}
        row.update({k: v for k, v in info.items() if k != "오류"})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows).set_index("기업명"), use_container_width=True)

with tab2:
    if not api_key:
        st.info("👈 왼쪽 사이드바에서 OpenAI API Key를 입력하면 챗봇을 사용할 수 있습니다.")
    else:
        # 채팅 히스토리 초기화
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # 대화 초기화 버튼
        if st.button("🗑️ 대화 초기화"):
            st.session_state.messages = []
            st.rerun()

        # 이전 대화 출력
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # 사용자 입력
        if prompt := st.chat_input("제지 기업 주식에 대해 질문하세요..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("분석 중..."):
                    try:
                        client = OpenAI(api_key=api_key)
                        reply = get_ai_response(
                            client,
                            st.session_state.messages[:-1] + [{"role": "user", "content": prompt}],
                            context_str,
                        )
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    except Exception as e:
                        err_msg = f"오류가 발생했습니다: {e}"
                        st.error(err_msg)
