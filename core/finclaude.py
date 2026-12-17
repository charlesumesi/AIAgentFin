"""Financial Stocks Forecasting Agent logic (imported by appclaude.py for Streamlit)"""

import os
from datetime import date, timedelta
from typing import Iterator

from phi.agent import Agent, RunResponse
from phi.model.openai import OpenAIChat
from phi.tools.yfinance import YFinanceTools
from phi.tools.googlesearch import GoogleSearch


def get_openai_api_key() -> str:
    """Return the OpenAI API key.

    Production (Streamlit Cloud): read from st.secrets.
    Development (local): fall back to the .env file / environment variables.
    """
    try:
        import streamlit as st
        key = st.secrets["OPENAI_API_KEY"] # Note that this has been deliberately corrupted
        if key:
            return key
    except Exception:
        # No secrets.toml locally, or key missing from it: fall back to .env
        pass

    from dotenv import load_dotenv
    load_dotenv(".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Add it to Streamlit secrets (production) "
            "or to a local .env file (development)."
        )
    return key


def build_team(api_key: str | None = None) -> Agent:
    """Create the specialist agents and the unified investment analysis team."""
    api_key = api_key or get_openai_api_key()

    # Market Sentiment Evaluator
    market_sentiment_bot = Agent(
        name="Market Sentiment Evaluator",
        role="Analyze and interpret financial news articles",
        model=OpenAIChat(id="gpt-4o-mini", api_key=api_key),
        tools=[GoogleSearch(), YFinanceTools(company_news=True)],
        instructions=[
            "Identify relevant news articles for each company and assess their sentiment critically.",
            "Assign sentiment ratings from 1 (very negative) to 10 (very positive) with justification and references.",
            "Provide specific sources, detailed reasoning, and relevant article links."
        ],
        show_tool_calls=True,
        markdown=True,
    )

    # Financial Insights Agent
    financial_data_bot = Agent(
        name="Financial Insights Agent",
        role="Extract and analyze essential company financial data with a structured analytical approach",
        model=OpenAIChat(id="gpt-4o-mini", api_key=api_key),
        tools=[YFinanceTools(stock_price=True, company_info=True, stock_fundamentals=True, analyst_recommendations=True)],
        instructions=[
            "Gather stock prices, analyst ratings, and key financial metrics.",
            "Emphasize company fundamentals and trends, structuring the data in tables with meaningful insights."
        ],
        show_tool_calls=True,
        markdown=True,
    )

    # Deep Financial Analytics Agent
    deep_financials_bot = Agent(
        name="Deep Financial Analytics Agent",
        role="Extract and analyze extensive company financial data with a structured and data-driven approach",
        model=OpenAIChat(id="gpt-4o-mini", api_key=api_key),
        tools=[YFinanceTools(company_info=True, key_financial_ratios=True, income_statements=True, historical_prices=True)],
        instructions=[
            "Gather key financial ratios, income statements, balance sheets, cash flow reports, and historical price data.",
            "Highlight company fundamentals and trends, structuring the data in tables with meaningful insights."
        ],
        show_tool_calls=True,
        markdown=True,
    )

    # Strategic Investment Advisor
    investment_strategy_bot = Agent(
        name="Strategic Investment Advisor",
        role="An experienced portfolio manager tasked with making data-driven investment decisions through critical evaluation.",
        model=OpenAIChat(id="gpt-4o", api_key=api_key),
        instructions=[
            "Verify outputs for accuracy and completeness.",
            "Analyze data holistically to determine a final sentiment score (1-10) with justification.",
            "After careful assessment, provide a clear BUY, SELL, or HOLD recommendation for the stock."
        ],
        show_tool_calls=True,
        markdown=True,
    )

    # Unified Investment Intelligence Team
    today = date.today().strftime("%Y-%m-%d")
    investment_analysis_team = Agent(
        model=OpenAIChat(id="gpt-4o-mini", api_key=api_key),
        team=[market_sentiment_bot, financial_data_bot, deep_financials_bot, investment_strategy_bot],
        instructions=[
            "Integrate insights from all specialized agents to deliver a comprehensive, data-backed investment analysis.",
            f"Ensure all references and data points include timestamps, maintaining relevance as of {today}.",
            "Structure findings in clear tables for transparency, ensuring conclusions are data-driven.",
            "Explain the analytical methodology and always provide a definitive BUY, SELL, or HOLD recommendation.",
            "Format the answer in Markdown with three level-2 headings: '## 1. Sentiment Analysis', "
            "'## 2. Financial Data' and '## 3. Consolidated Analysis and Investment Recommendation', "
            "using '###' sub-headings, Markdown tables, bold text and bullet points within each section.",
        ],
        # Off for the team, so "Running: transfer_task_to_..." lines don't clutter the web answer
        show_tool_calls=False,
        markdown=True,
    )
    return investment_analysis_team


def build_prompt(ticker: str) -> str:
    """The analysis prompt (same content as the notebook), with the ticker and month filled in."""
    first_of_this_month = date.today().replace(day=1)
    previous_month = (first_of_this_month - timedelta(days=1)).strftime("%B %Y")
    return (
        f"Analyze the sentiment for the presented company for the previous month, {previous_month} "
        f"(your context is up-to-date as of today's date, {date.today():%Y-%m-%d}): {ticker} \n\n"
        "1. **Sentiment Analysis**: Search for relevant news articles and interpret the sentiment for each company. Provide the sentiment score\n"
        "2. **Financial Data**: Analyze stock price and company fundamental financial metrics and other resources. Highlight key trends\n"
        "3. **Consolidated Analysis**: Combine the insights from the various sources such as sentiment analysis and financial data to assign a final BUY, SELL or HOLD recommendation\n\n"
        "Ensure your response is accurate, comprehensive, analytical and well-reasoned. Include references to sources with publication dates."
    )


def stream_analysis(team: Agent, ticker: str) -> Iterator[str]:
    """Web-friendly replacement for team.print_response(PROMPT, stream=True).

    Yields the answer as text chunks, for the Streamlit UI to render.
    """
    for chunk in team.run(build_prompt(ticker), stream=True):
        if isinstance(chunk, RunResponse) and isinstance(chunk.content, str):
            yield chunk.content


# Local test without Streamlit:  python finclaude.py NVDA
if __name__ == "__main__":
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    for piece in stream_analysis(build_team(), symbol):
        print(piece, end="", flush=True)
    print()
