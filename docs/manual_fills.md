# Backfill trades from a brokerage export

Use this for **completed stock or ETF purchases and sales** that happened outside Daily Investor. Importing records history; it does not place an order or make the broker repeat a trade. Manual sales can affect the system’s future buy cooldowns. Preview before applying.

1. Copy the [blank CSV template](manual_fills_template.csv) to a private location outside the repository. Export executed trades from your broker, then map them to the template. This is a standard format, not a parser for a broker’s entire account statement.
2. Keep one row per completed order. Combine multiple executions of the same order using total shares and the quantity-weighted average price. Remove pending orders, unfilled cancellations, dividends, cash transfers, splits, options and fees. Use a separate file for each account and currency; import only USD trades belonging to the portfolio you are updating.
3. Preview and check the dates, share quantities, amounts and classifications. Apply the **same file** only once they match your records.

CSV imports read the whole file by default. The 90-day default applies only to Robinhood order history. Set `--since` to the earliest date you want to include. For example, to start January 1, 2026:

```sh
.venv/bin/daily-investor backfill-manual --since 2026-01-01 --from-csv ~/Downloads/fills.csv --broker example
.venv/bin/daily-investor backfill-manual --since 2026-01-01 --from-csv ~/Downloads/fills.csv --broker example --apply
```

Replace `example` with a consistent broker label. It separates IDs from other brokers; it does not convert native statements. Use `--broker robinhood` for Robinhood exports to keep the original order IDs for matching. Omitting the flag also preserves explicit IDs. Use the same label for preview and apply, and for every later export from this source.

The template is empty so importing it cannot add example trades. For illustration only:

```csv
symbol,side,quantity,price,executed_at,amount,order_id
BRK.B,buy,0.25,400,2026-01-02T09:31:00-05:00,100.00,example-001
BRK.B,sell,0.10,405,2026-01-05T15:00:00Z,,example-002
```

- **symbol / side**: retain the ticker’s punctuation. Use `buy` or `sell`, not signed quantities.
- **quantity / price**: positive decimal numbers, no currency signs or thousands separators. Price is per share.
- **executed_at**: execution time, not settlement date. Include the offset or `Z`. A timestamp without an offset is UTC; a date alone means midnight UTC. Date-only records cannot distinguish otherwise identical orders.
- **amount**: optional gross value before fees, within one cent of quantity × price. Leave blank to calculate it.
- **order_id**: strongly preferred. Use the original unique broker ID as text and preserve leading zeroes. An ID shared by two different orders is ambiguous. Give each non-Robinhood source its own `--broker` label if IDs can overlap.

## Read the preview

Only `manual` rows are eligible to write. That label means no matching bot record was found, not proof you placed the order yourself. Check older trades against your statements. `bot` and `backfilled` are already accounted for; `probable_bot` is an uncertain historical match that is skipped. If a row looks wrong, stop before applying.

**Was a sale a loss?** The import compares the sale price with the average cost that Daily Investor stored at its last run before the sale, at most 35 days earlier. A stock split after the sale does not disturb this. Without a usable stored cost it takes today’s average cost at Robinhood. If that cannot settle it either, the result is unknown. This happens when:

- the sale is in a CSV without `--broker robinhood` (the stored costs belong to the Robinhood account);
- the last run never saw the stock, for example one bought and sold between two runs, or an ETF;
- shares were bought between that run and the sale, and the sale price lies between the old cost and the price paid;
- the price changed by a factor of 1.4 or more between that run and the sale, which can be a split.

The preview lists such a sale with the reason. An unknown sale counts as a loss: Daily Investor waits out the longer cooldown and the 30-day wash-sale block before it buys the stock back, and `was_loss_estimate` stays empty. An average cost is not a reconstruction of the lots sold. Do not use these records as tax calculations.

## Avoid counting the same trade twice

Without an order ID, a stable key uses the broker label, ticker, side, UTC time, shares and price, not the file name or row number. Keep the same label and ID convention across overlapping files. Changing a price, adding an ID later, or mixing ID-less CSV rows with broker history may create a different record. Never apply both versions without checking. Identical rows in the same file are rejected; give distinct trades their own IDs. A label is not a separate portfolio.

Use UTF-8 CSV with the five required headers and either or both optional headers. Extra columns, duplicate IDs, malformed dates or invalid numbers reject the file before import. Correct the reported rows and preview again. No artificial strategy decision or model outcome is created from these rows.
