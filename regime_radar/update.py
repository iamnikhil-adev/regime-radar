import sys

from regime_radar.config import PRICES, REQUIRED
from regime_radar.fetch import check_usdinr, download, validate, write_notes


def main() -> int:
    try:
        raw = download()
    except RuntimeError as e:
        print(f"Update failed, existing data kept: {e}", file=sys.stderr)
        return 1
    df, flagged = validate(raw)
    have = set(df["ticker"])
    missing = [t for t in REQUIRED if t not in have]
    if missing:
        print(f"Required tickers missing, existing data kept: {missing}", file=sys.stderr)
        return 1
    notes = [f"- Dropped (no data): {sorted(set(raw['ticker']) - have)}"]
    notes += [f"- Suspicious move, kept: {r.ticker} {r.date} {r.move:.0%}" for r in flagged.itertuples()]
    warning = check_usdinr(df)
    if warning:
        notes.append(f"- {warning}")
    write_notes(notes)
    PRICES.parent.mkdir(exist_ok=True)
    df.to_parquet(PRICES, index=False)
    print(f"Saved {len(df)} rows, {df['date'].max()} latest")
    return 0


if __name__ == "__main__":
    sys.exit(main())
