# Nifty 500 Screener & MarketCausal AI

Full-stack NSE Nifty 500 equity screening, quantitative factor analysis, statistical arbitrage pairs lab, financial statement dashboards, Ask AI assistant, and a dedicated **MarketCausal AI Financial News & Bullish Recommendations** page (`/news`), backed exclusively by **PostgreSQL**.

---

## Key Features & Routes

- `/` — Market Pulse, Visual Screener, Stock Overview, 10 Analysis Models, Stock Comparison & Ask AI
- `/news` — MarketCausal AI News & Signals (RSS wire aggregation, Root Cause & 4-part Detailed Reports, Company Impact Matrix, Macro Diagnostics, Custom Headline Analyzer, Auto-Refresh Scheduler, and Bullish Stock Recommendations from curated setups + live PostgreSQL Nifty 500 screening)
- `/quant/<ticker>` — Quantitative factor percentiles, drawdown, Sharpe/Sortino & indicator history explorer
- `/stat_arb` & `/stat_arb/<ticker>` — Cointegration & out-of-sample pairs trading backtester
- `/cashflow/<ticker>`, `/balance_sheet/<ticker>`, `/income_statement/<ticker>` — Interactive financial statement dashboards

---

## Architecture & Data Access (PostgreSQL-Only)

All stock and news data is stored in and accessed **exclusively via PostgreSQL** (`tools/db.py`). Raw CSV datasets (`nifty_500_data.csv`, `latest_snapshot.csv`, `stock_data/`, `data/`) are excluded from both GitHub (`.gitignore`) and Docker images (`.dockerignore`).

- **PostgreSQL Tables (`tools/db.py`)**:
  - `stock_fundamentals` — 500 Nifty 500 fundamental profiles
  - `stock_snapshot` — enriched scanning universe + `As_of` date
  - `stock_prices` — daily OHLCV + computed technical indicators
  - `stock_financial_statements` — annual & quarterly balance sheets, income statements, and cash flows
  - `news_events` & `news_scheduler_state` — MarketCausal AI events and refresh schedule state
- **Container Startup (`entrypoint.sh`)**:
  - Verifies PostgreSQL connectivity and creates schema tables/indexes if needed (`init_schema()`).
  - Starts `scheduler.py` (if `ENABLE_DAILY_UPDATE=1`) to refresh data directly in PostgreSQL, then starts `gunicorn` (`WEB_WORKERS=1`, `WEB_THREADS=8`).

---

## Local Development Setup

1. **Create `.env` from `.env.example`**:
   ```bash
   cp .env.example .env
   ```
   ```env
   GOOGLE_API_KEY=your-google-api-key
   DATABASE_URL=postgresql+psycopg://postgres:your-password@localhost:5432/nifty500_screener
   ENABLE_NEWS_SCHEDULER=1
   ```

2. **Install dependencies & initialize PostgreSQL**:
   ```bash
   createdb -U postgres nifty500_screener
   pip install -r requirements.txt
   ```
   - If you have local CSV datasets to import into a brand-new database once, run:
     ```bash
     python migrate_to_postgres.py --verify
     ```
   - Or populate directly from Yahoo Finance into PostgreSQL using `refresh_fundamentals.py`, `download_data.py`, `compute_indicators.py`, `build_snapshot.py`, and `refresh_financials.py`.

3. **Run the app**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` (and `http://127.0.0.1:5000/news`).

---

## Building the Docker Image

The Docker image contains application code only (no CSV datasets or `.env` secrets):

```bash
docker build -t nifty-500-screener:latest .
```

For cross-architecture builds (e.g. Windows/Mac ARM targeting an `amd64` Linux server):
```bash
docker buildx build --platform linux/amd64 -t nifty-500-screener:latest --load .
```

---

## Hosting with Docker Compose (Bundled PostgreSQL)

Use `docker-compose.yml` when hosting both the Flask app and PostgreSQL together on a server.

1. **Configure `.env` on the server (`chmod 600 .env`)**:
   ```env
   GOOGLE_API_KEY=your-google-api-key
   POSTGRES_USER=nifty_user
   POSTGRES_PASSWORD=change-to-strong-password
   POSTGRES_DB=nifty500_screener
   POSTGRES_PORT=5432
   DOCKER_DATABASE_URL=postgresql+psycopg://nifty_user:change-to-strong-password@postgres:5432/nifty500_screener
   ENABLE_DAILY_UPDATE=1
   ENABLE_NEWS_SCHEDULER=1
   RELOAD_TOKEN=change-to-random-secret
   ```
   > Inside Docker Compose, `screener` connects to PostgreSQL over the internal Compose network using hostname `postgres` (`@postgres:5432`).

2. **Build and launch**:
   ```bash
   docker compose up --build -d
   ```
   PostgreSQL data persists in the named Docker volume `pgdata:/var/lib/postgresql/data`.

3. **Permissions on Linux servers**:
   - Keep `.env` restricted (`chmod 600 .env`); it is mounted read-only as `./.env:/app/.env:ro`.
   - On SELinux-enforcing hosts (RHEL/Rocky/Fedora), append `:ro,Z` to the `.env` volume mount in `docker-compose.yml`.
   - If using a host folder instead of the `pgdata` named volume for Postgres, `postgres:16-alpine` runs as UID/GID `70`:
     ```bash
     sudo mkdir -p /srv/nifty500/pgdata
     sudo chown -R 70:70 /srv/nifty500/pgdata
     ```

---

## Connecting to a Cloud-Hosted PostgreSQL Database

If your database is hosted in the cloud (AWS RDS, Google Cloud SQL, Supabase, Neon, Render, Railway, or Azure Database for PostgreSQL), pass its connection string via `DATABASE_URL`.  
`tools/db.py` automatically normalizes `postgres://` and `postgresql://` URLs to `postgresql+psycopg://`.

### 1. Populate the Cloud Database (One-Time, If Empty)
From a machine with your local CSVs (or via the daily pipeline scripts), point `DATABASE_URL` to your cloud database and run:
```bash
export DATABASE_URL="postgresql+psycopg://user:password@cloud-db-host:5432/nifty500_screener?sslmode=require"
python migrate_to_postgres.py --verify
```

### 2. Run the Container Against the Cloud Database

#### Option A: Standalone Docker Container
```bash
docker run -d \
  --name nifty-500-screener \
  -p 5000:5000 \
  --env-file /etc/nifty500/prod.env \
  --restart unless-stopped \
  nifty-500-screener:latest
```
Example `/etc/nifty500/prod.env` (`chmod 600 /etc/nifty500/prod.env`):
```env
TZ=Asia/Kolkata
PORT=5000
DATABASE_URL=postgresql+psycopg://user:password@cloud-db-host:5432/nifty500_screener?sslmode=require
GOOGLE_API_KEY=your-google-api-key
ENABLE_DAILY_UPDATE=1
ENABLE_NEWS_SCHEDULER=1
RELOAD_TOKEN=change-to-random-secret
WEB_WORKERS=1
WEB_THREADS=8
WEB_TIMEOUT=120
```

#### Option B: Docker Compose Without the Bundled `postgres` Container
Set `DOCKER_DATABASE_URL` in `.env` to your cloud Postgres URL, then start only `screener`:
```bash
docker compose up --build -d --no-deps screener
```

#### Option C: PostgreSQL Running Directly on the Same Linux Host
1. Use `host.docker.internal` instead of `localhost` in `DATABASE_URL` and pass `--add-host=host.docker.internal:host-gateway` to `docker run`.
2. Ensure PostgreSQL `postgresql.conf` (`listen_addresses`) and `pg_hba.conf` + host firewall permit connections from the Docker bridge subnet on port `5432`.

---

## Production & Security Checklist

- **Keep `WEB_WORKERS=1`** (scale concurrency with `WEB_THREADS=8`): in-memory caches cleared by `POST /api/reload` and the background `NewsScheduler` live per worker process.
- **Protect `/api/reload`**: Set `RELOAD_TOKEN` and pass it via `X-Reload-Token`.
- **Reverse Proxy & Ports**: Behind Nginx/Caddy/Traefik, bind `-p 127.0.0.1:5000:5000` and avoid exposing port `5432` publicly.
- **SSL**: Include `?sslmode=require` in `DATABASE_URL` for managed cloud PostgreSQL providers.
