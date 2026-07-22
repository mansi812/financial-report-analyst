# Data folder

Drop financial PDFs here — the analyst indexes everything in this folder.

## What to use (all free & public)
- **10-K / 10-Q annual & quarterly reports** — download from the
  [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar) full-text search (free).
- **Earnings press releases / shareholder letters** — from company investor-relations pages.

## Tips for a good demo
- Use **2 companies** (e.g. Apple + Microsoft) or **2 years of one company** so you can
  show off *cross-document comparison* ("compare revenue growth").
- Name files clearly, e.g. `AAPL_10K_2023.pdf`, `MSFT_10K_2023.pdf` — the ingester
  parses the file name into `company` and `year` metadata for filtering.
- Prefer **text-based** PDFs (not scanned images). SEC filings are text-based.

> Filenames are parsed as `{COMPANY}_{TYPE}_{YEAR}.pdf` when possible. Anything that
> doesn't match still works; it just won't get company/year tags.
