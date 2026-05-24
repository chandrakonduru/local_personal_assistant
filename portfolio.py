"""
Portfolio valuation — computes your CURRENT holdings and profit/loss
by combining your transaction CSV with live stock prices from Yahoo Finance.

Holdings are derived from 'Buy' transactions (shares + cost basis).
Current prices are fetched live via yfinance (needs internet).
"""

from pathlib import Path

from ingest import _parse_currency, _read_csv_robust


# Yahoo Finance uses '-' instead of '.' for class shares (e.g. BRK.B -> BRK-B)
def _to_yahoo_ticker(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-")


def compute_holdings(csv_path: str) -> dict:
    """
    From a Robinhood-style transaction CSV, compute per-ticker:
      - shares held (sum of Buy quantities)
      - cost basis (sum of Buy amounts spent)
    Returns {ticker: {"shares": float, "cost": float}}
    """
    df = _read_csv_robust(csv_path).dropna(how="all")

    # Need these columns to compute holdings
    needed = {"Instrument", "Quantity", "Amount", "Trans Code"}
    if not needed.issubset(set(df.columns)):
        return {}

    holdings = {}
    buys = df[df["Trans Code"].astype(str).str.strip() == "Buy"]
    for _, row in buys.iterrows():
        ticker = str(row["Instrument"]).strip()
        if not ticker or ticker.lower() == "nan":
            continue
        qty = _parse_currency(row["Quantity"]) or 0.0
        amt = _parse_currency(row["Amount"]) or 0.0  # negative (money out)
        h = holdings.setdefault(ticker, {"shares": 0.0, "cost": 0.0})
        h["shares"] += qty
        h["cost"] += abs(amt)
    return holdings


def fetch_prices(tickers: list[str]) -> dict:
    """Fetch the latest price for each ticker from Yahoo Finance."""
    import yfinance as yf

    prices = {}
    for t in tickers:
        yahoo = _to_yahoo_ticker(t)
        try:
            tk = yf.Ticker(yahoo)
            # fast_info is the quickest reliable source of the last price
            price = None
            try:
                price = tk.fast_info.get("last_price")
            except Exception:
                price = None
            if not price:
                hist = tk.history(period="1d")
                if not hist.empty:
                    price = float(hist["Close"].iloc[-1])
            prices[t] = float(price) if price else None
        except Exception:
            prices[t] = None
    return prices


def value_portfolio(csv_path: str) -> dict:
    """
    Combine holdings + live prices into a full valuation.
    Returns a dict with per-ticker detail and overall totals.
    """
    holdings = compute_holdings(csv_path)
    if not holdings:
        return {"error": "Could not compute holdings — is this a transaction CSV with Instrument/Quantity/Amount/Trans Code columns?"}

    prices = fetch_prices(list(holdings.keys()))

    rows = []
    total_cost = 0.0
    total_value = 0.0
    for ticker, h in sorted(holdings.items()):
        price = prices.get(ticker)
        shares = h["shares"]
        cost = h["cost"]
        value = (shares * price) if price else None
        pl = (value - cost) if value is not None else None
        pl_pct = (pl / cost * 100) if (pl is not None and cost) else None

        rows.append({
            "ticker": ticker,
            "shares": shares,
            "cost": cost,
            "price": price,
            "value": value,
            "pl": pl,
            "pl_pct": pl_pct,
        })
        total_cost += cost
        if value is not None:
            total_value += value

    total_pl = total_value - total_cost
    total_pl_pct = (total_pl / total_cost * 100) if total_cost else 0.0

    return {
        "rows": rows,
        "total_cost": total_cost,
        "total_value": total_value,
        "total_pl": total_pl,
        "total_pl_pct": total_pl_pct,
    }


def format_valuation_markdown(result: dict) -> str:
    """Format the valuation result as a clean markdown report."""
    if "error" in result:
        return f"⚠️ {result['error']}"

    lines = ["## 📈 Current Portfolio Valuation", ""]
    lines.append("| Ticker | Shares | Cost Basis | Current Price | Current Value | Profit/Loss | % |")
    lines.append("|--------|-------:|-----------:|--------------:|--------------:|------------:|--:|")

    for r in result["rows"]:
        price = f"${r['price']:,.2f}" if r["price"] else "N/A"
        value = f"${r['value']:,.2f}" if r["value"] is not None else "N/A"
        if r["pl"] is not None:
            sign = "🟢" if r["pl"] >= 0 else "🔴"
            pl = f"{sign} ${r['pl']:,.2f}"
            pct = f"{r['pl_pct']:+.1f}%"
        else:
            pl, pct = "N/A", "N/A"
        lines.append(
            f"| {r['ticker']} | {r['shares']:.4f} | ${r['cost']:,.2f} | {price} | {value} | {pl} | {pct} |"
        )

    tp = result["total_pl"]
    emoji = "🟢" if tp >= 0 else "🔴"
    lines.append("")
    lines.append(f"**Total invested (cost basis):** ${result['total_cost']:,.2f}")
    lines.append(f"**Current market value:** ${result['total_value']:,.2f}")
    lines.append(f"**{emoji} Total Profit/Loss:** ${tp:,.2f} ({result['total_pl_pct']:+.1f}%)")
    lines.append("")
    lines.append("> ℹ️ Prices are live from Yahoo Finance. Profit/loss = current value − what you paid (from Buy transactions). Dividends received are separate income.")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "my_documents/RobinhoodRothIRAInverstingHistory.csv"
    print(f"Valuing portfolio from: {csv}\nFetching live prices...\n")
    result = value_portfolio(csv)
    print(format_valuation_markdown(result))
