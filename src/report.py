import os
import textwrap
import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import config

BLUE = "#3498db"
ORANGE = "#e67e22"
GREEN = "#2ecc71"
BLACK = "#000000"

CHARTS = [
    ("prediction_vs_actual.png", "Figure 1. Predicted vs actual cumulative price path (last 100 days)"),
    ("strategy_backtest.png", "Figure 2. Strategy backtest: AI vs ARIMA vs Buy & Hold"),
    ("drawdown_chart.png", "Figure 3. Portfolio drawdown comparison"),
    ("rolling_sharpe.png", "Figure 4. 20-day rolling annualized Sharpe ratio"),
    ("shap_importance.png", "Figure 5. SHAP feature importance (mean |SHAP| value)"),
]

def _metric_float(metrics, key, default=0.0):
    try:
        return float(metrics.get(key, default))
    except (TypeError, ValueError):
        return default

def _load_metrics(base_dir):
    path = os.path.join(base_dir, config.RESULTS_DIR, "metrics.txt")
    metrics = {}
    if not os.path.exists(path):
        return metrics
    with open(path) as f:
        for line in f:
            key, _, value = line.partition(":")
            metrics[key.strip()] = value.strip()
    return metrics

def _wrap_lines(lines, width=95):
    return "\n".join(w for line in lines for w in (textwrap.wrap(line, width) or [""]))

def _text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=16, y=0.96)
    fig.text(0.08, 0.92, _wrap_lines(lines), fontsize=10.5, va="top", ha="left", linespacing=1.5)
    pdf.savefig(fig)
    plt.close(fig)

def _title_page(pdf, date_str):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.patch.set_facecolor("white")
    fig.text(0.5, 0.72, "Quantitative Crypto AI Pipeline", fontsize=24, ha="center", weight="bold")
    fig.text(0.5, 0.66, "Deep Learning (GPT-Style Transformer) vs Classical Statistics (ARIMA)",
             fontsize=14, ha="center", color="#555555")
    fig.text(0.5, 0.60, "Thesis Report", fontsize=14, ha="center", color="#555555")
    fig.text(0.5, 0.48, f"Generated on {date_str}", fontsize=11, ha="center", color="#888888")
    pdf.savefig(fig)
    plt.close(fig)

def _summary_page(pdf, metrics):
    dm_stat = _metric_float(metrics, "dm_stat")
    dm_p = _metric_float(metrics, "dm_p_value")
    lines = []
    lines.append("METHODOLOGY")
    lines.append("")
    lines.append("- Dataset: BTC-USD daily OHLCV, loaded from the local CSV cache (btc.csv).")
    lines.append("- Evaluation: the last 100 trading days are held out as a test window.")
    lines.append("- Model: GPT-style decoder-only Transformer with 9 technical indicators as features")
    lines.append("  and a 30-day context window. Pretrained on S&P 500 (^GSPC), then fine-tuned on")
    lines.append(f"  BTC as a {len(config.SEEDS)}-seed ensemble (seeds {', '.join(map(str, config.SEEDS))}).")
    lines.append("- Baseline: classical ARIMA with recursive one-step expanding-window forecasts.")
    lines.append("- Strategy: BUY/SELL/HOLD signals from the predicted log-return threshold")
    lines.append(f"  (±{config.SIGNAL_THRESHOLD * 100:.1f}%).")
    lines.append(f"- Costs: {config.TRANSACTION_FEE * 100:.1f}% transaction cost on every position change.")
    lines.append("- Significance test: Diebold-Mariano test comparing squared prediction errors.")
    lines.append("")
    lines.append("KEY RESULTS")
    lines.append("")
    if metrics:
        lines.append(f"- Diebold-Mariano test: stat = {dm_stat:.3f}, p-value = {dm_p:.4f}.")
        if dm_p < 0.05:
            lines.append("  The deep learning ensemble is significantly more accurate than the")
            lines.append("  ARIMA baseline at the 5% significance level.")
        else:
            lines.append("  No significant difference in forecast accuracy was detected between")
            lines.append("  the deep learning ensemble and the ARIMA baseline.")
        lines.append("- Detailed numbers are in the comparison table on the next page and in")
        lines.append("  results/metrics.txt.")
    else:
        lines.append("- Run the prediction step first to generate the metrics.")
    _text_page(pdf, "Report Summary", lines)

def _paragraph(fig, y, text, fontsize=10, weight="normal"):
    for line in textwrap.wrap(text, 95):
        fig.text(0.08, y, line, fontsize=fontsize, va="top", weight=weight)
        y -= 0.022
    return y

def _comparison_table_page(pdf, metrics):
    fig, ax = plt.subplots(figsize=(8.27, 11.69))
    ax.axis("off")
    fig.suptitle("Performance Comparison: Deep Learning vs Classical Statistics", fontsize=15, y=0.96)

    ai_r = _metric_float(metrics, "ai_total_return")
    arima_r = _metric_float(metrics, "arima_total_return")
    bh_r = _metric_float(metrics, "buy_and_hold_total_return")
    ai_s = _metric_float(metrics, "ai_annualized_sharpe")
    arima_s = _metric_float(metrics, "arima_annualized_sharpe")
    bh_s = _metric_float(metrics, "buy_and_hold_annualized_sharpe")
    ai_hit = _metric_float(metrics, "ai_hit_rate")
    arima_hit = _metric_float(metrics, "arima_hit_rate")
    ai_dd = _metric_float(metrics, "ai_max_drawdown_pct")
    bh_dd = _metric_float(metrics, "buy_and_hold_max_drawdown_pct")

    rows = [
        ("Metric", "Deep Learning", "ARIMA", "Buy & Hold"),
        ("Total return (%)", f"{ai_r * 100:.2f}", f"{arima_r * 100:.2f}", f"{bh_r * 100:.2f}"),
        ("Annualized Sharpe", f"{ai_s:.3f}", f"{arima_s:.3f}", f"{bh_s:.3f}"),
        ("Hit rate (%)", f"{ai_hit * 100:.1f}", f"{arima_hit * 100:.1f}", "n/a"),
        ("Max drawdown (%)", f"{ai_dd:.2f}", "n/a", f"{bh_dd:.2f}"),
    ]
    table = ax.table(cellText=rows, loc="center", colWidths=[0.35, 0.2, 0.2, 0.2], cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.2)
    for j in range(4):
        cell = table[0, j]
        cell.set_facecolor("#dfe6e9")
        cell.set_text_props(weight="bold")

    dm_stat = _metric_float(metrics, "dm_stat")
    dm_p = _metric_float(metrics, "dm_p_value")
    fee = _metric_float(metrics, "transaction_fee")
    thresh = _metric_float(metrics, "signal_threshold")
    days = metrics.get("test_days", "100")

    y = _paragraph(fig, 0.30,
                   f"Evaluation window: the last {days} trading days. Signal threshold: ±{thresh * 100:.1f}%. "
                   f"Transaction cost: {fee * 100:.1f}% per position change.")
    _paragraph(fig, y,
               f"Diebold-Mariano test: stat = {dm_stat:.3f}, p-value = {dm_p:.4f} "
               f"(H0: the two forecasts have equal accuracy).",
               weight="bold")
    pdf.savefig(fig)
    plt.close(fig)

def _comparison_bar_page(pdf, metrics):
    labels = ["Deep Learning", "ARIMA", "Buy & Hold"]
    colors = [BLUE, ORANGE, BLACK]
    total_returns = [_metric_float(metrics, "ai_total_return") * 100,
                     _metric_float(metrics, "arima_total_return") * 100,
                     _metric_float(metrics, "buy_and_hold_total_return") * 100]
    sharpes = [_metric_float(metrics, "ai_annualized_sharpe"),
               _metric_float(metrics, "arima_annualized_sharpe"),
               _metric_float(metrics, "buy_and_hold_annualized_sharpe")]

    fig, axes = plt.subplots(1, 2, figsize=(11.69, 4.5))
    axes[0].bar(labels, total_returns, color=colors, alpha=0.85)
    axes[0].axhline(0, color="#999999", linewidth=0.8)
    axes[0].set_title("Total Return (%)", fontsize=12)
    axes[1].bar(labels, sharpes, color=colors, alpha=0.85)
    axes[1].axhline(0, color="#999999", linewidth=0.8)
    axes[1].set_title("Annualized Sharpe Ratio", fontsize=12)
    for ax in axes:
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_axisbelow(True)
    fig.suptitle("Strategy Comparison", fontsize=15, y=1.02)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

def _image_page(pdf, path, caption):
    if not os.path.exists(path):
        return
    img = plt.imread(path)
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.86])
    ax.imshow(img)
    ax.axis("off")
    fig.suptitle(caption, fontsize=13, y=0.97)
    pdf.savefig(fig)
    plt.close(fig)

def _decision_page(pdf, decision):
    lines = []
    if decision is None:
        lines.append("The daily trading decision step was not run.")
    else:
        lines.append(f"Current (last close) BTC price: ${decision['last_close']:,.2f}")
        lines.append("")
        lines.append("Deep Learning ensemble:")
        lines.append(f"    Expected log-return: {decision['ai_log_ret'] * 100:+.3f}%")
        lines.append(f"    Target price (T+1):  ${decision['ai_price']:,.2f}")
        lines.append(f"    Recommendation:      {decision['ai_signal']}")
        lines.append("")
        lines.append("Classical statistics (ARIMA):")
        lines.append(f"    Expected log-return: {decision['arima_log_ret'] * 100:+.3f}%")
        lines.append(f"    Target price (T+1):  ${decision['arima_price']:,.2f}")
        lines.append(f"    Recommendation:      {decision['arima_signal']}")
        lines.append("")
        lines.append(f"Consensus: {decision['consensus']}")
    _text_page(pdf, "Daily Trading Decision (T+1)", lines)

def generate_report(decision=None):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(base_dir, config.RESULTS_DIR)
    os.makedirs(results_dir, exist_ok=True)

    metrics = _load_metrics(base_dir)

    if decision is None:
        from trade import autonomous_trading_decision
        decision = autonomous_trading_decision()

    date_str = datetime.date.today().strftime("%Y-%m-%d")
    out_path = os.path.join(results_dir, "report.pdf")
    with PdfPages(out_path, metadata={"Title": "Quantitative Crypto AI Pipeline - Thesis Report"}) as pdf:
        _title_page(pdf, date_str)
        _summary_page(pdf, metrics)
        _comparison_table_page(pdf, metrics)
        _comparison_bar_page(pdf, metrics)
        for name, caption in CHARTS:
            _image_page(pdf, os.path.join(results_dir, name), caption)
        _decision_page(pdf, decision)
    print(f"Report saved to {os.path.relpath(out_path, base_dir)}")

if __name__ == "__main__":
    generate_report()
