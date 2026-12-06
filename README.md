# Nifty 500 Screener & MarketCausal AI

Full-stack NSE Nifty 500 equity screening, quantitative factor analysis, statistical arbitrage pairs lab, financial statement dashboards, Ask AI assistant, and a dedicated **MarketCausal AI Financial News & Bullish Recommendations** page (`/news`), backed by **PostgreSQL**.

---

## Key Features & Routes

- `/` — Market Pulse, Visual Screener, Stock Overview, 10 Analysis Models, Stock Comparison & Ask AI
- `/news` — MarketCausal AI News & Signals (RSS wire aggregation, Root Cause & 4-part Detailed Reports, Company Impact Matrix, Macro Diagnostics, Custom Headline Analyzer, Auto-Refresh Scheduler, and Bullish Stock Recommendations from curated setups + live PostgreSQL Nifty 500 screening)
- `/quant/<ticker>` — Quantitative factor percentiles, drawdown, Sharpe/Sortino & indicator history explorer
- `/stat_arb` & `/stat_arb/<ticker>` — Cointegration & out-of-sample pairs trading backtester
- `/cashflow/<ticker>`, `/balance_sheet/<ticker>`, `/income_statement/<ticker>` — Interactive financial statement dashboards

---

## Architecture & How Data Is Accessed

1. **PostgreSQL Primary Store (`tools/db.py`)**  
   When `DATABASE_URL` (or `PGHOST` + `PGDATABASE`) is configured, all application endpoints, tools, and pipeline scripts read and write PostgreSQL directly across these tables:
   - `stock_fundamentals` — 500 Nifty 500 fundamental profiles (`nifty_500_data`)
   - `stock_snapshot` — enriched scanning universe (`latest_snapshot` + `As_of`)
   - `stock_prices` — daily OHLCV + computed technical indicators (`stock_data`)
   - `stock_financial_statements` — annual & quarterly balance sheets, income statements, and cash flows (`data/`)
   - `news_events` & `news_scheduler_state` — MarketCausal AI events and refresh schedule state

2. **Container Startup & Auto-Seeding (`entrypoint.sh`)**  
   - At image build time (`Dockerfile`), `COPY . .` bakes the initial CSV datasets into `/app` inside the image while `.dockerignore` excludes `.env` and `.git/`.
   - On container startup, if `DATABASE_URL` is set and `PG_AUTO_SEED=1`, `entrypoint.sh` runs:
     ```bash
     python migrate_to_postgres.py --if-empty
     ```
     This creates missing tables/indexes and seeds any empty table from the CSVs under `/app`.
   - It then starts `scheduler.py` (if `ENABLE_DAILY_UPDATE=1`) and serves `app:app` via `gunicorn` (`WEB_WORKERS=1`, `WEB_THREADS=8`).

---

## Local Development Setup

1. **Create `.env` from `.env.example`**:
   ```bash
   cp .env.example .env
   ```
   Set your local PostgreSQL connection string and Gemini API key (optional, only required for Ask AI):
   ```env
   GOOGLE_API_KEY=your-google-api-key
   DATABASE_URL=postgresql+psycopg://postgres:your-password@localhost:5432/nifty500_screener
   PG_AUTO_SEED=1
   ENABLE_NEWS_SCHEDULER=1
   ```

2. **Create the PostgreSQL database & migrate CSV datasets**:
   ```bash
   createdb -U postgres nifty500_screener
   pip install -r requirements.txt
   python migrate_to_postgres.py --verify
   ```

3. **Run the app**:
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` (and `http://127.0.0.1:5000/news`).

---

## Hosting the Container with Docker Compose (Bundled PostgreSQL)

Use `docker-compose.yml` when hosting both the Flask app and PostgreSQL together on a VM/server.

### 1. Configure `.env` on the Server
```bash
cp .env.example .env
chmod 600 .env
```
Update `.env` with strong server credentials. Make sure `DOCKER_DATABASE_URL` matches `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`:
```env
GOOGLE_API_KEY=your-google-api-key
POSTGRES_USER=nifty_user
POSTGRES_PASSWORD=change-to-strong-password
POSTGRES_DB=nifty500_screener
POSTGRES_PORT=5432
DOCKER_DATABASE_URL=postgresql+psycopg://nifty_user:change-to-strong-password@postgres:5432/nifty500_screener
PG_AUTO_SEED=1
ENABLE_DAILY_UPDATE=1
ENABLE_NEWS_SCHEDULER=1
RELOAD_TOKEN=change-to-random-secret
```
> Inside Docker Compose, `screener` reaches the database over the internal Compose network using hostname `postgres` (`@postgres:5432`), not `localhost`.

### 2. Launch the Stack
```bash
docker compose up --build -d
```
- On first boot, `postgres` initializes `/var/lib/postgresql/data` inside the named `pgdata` volume, passes its `pg_isready` healthcheck, and `screener` runs `migrate_to_postgres.py --if-empty` automatically.
- Verify containers and logs:
  ```bash
  docker compose ps
  docker compose logs -f screener
  ```

### 3. Host Volume Paths & Permissions
- **Named volume (`pgdata`)**: Docker manages directory permissions automatically inside `postgres:16-alpine`.
- **If using a host directory instead of `pgdata`** (e.g., `/srv/nifty500/pgdata:/var/lib/postgresql/data`), `postgres:16-alpine` runs Postgres as UID/GID `70`:
  ```bash
  sudo mkdir -p /srv/nifty500/pgdata
  sudo chown -R 70:70 /srv/nifty500/pgdata
  ```
- **App bind mounts** (`./.env:/app/.env:ro`, `./stock_data:/app/stock_data`, `./nifty_500_data.csv:/app/nifty_500_data.csv`, `./latest_snapshot.csv:/app/latest_snapshot.csv`):
  - Keep `.env` readable only by the host deploy user (`chmod 600 .env`).
  - On Linux hosts with **SELinux enforcing** (RHEL/Rocky/Fedora), append `:Z` (or `:ro,Z` for `.env`) to the volume entries in `docker-compose.yml`.

---

## Connecting to a Cloud-Hosted Database

If your PostgreSQL database is hosted in the cloud (AWS RDS, Google Cloud SQL, Supabase, Neon, Render, Railway, or Azure Database for PostgreSQL), pass its connection string via `DATABASE_URL`.  
`tools/db.py` automatically normalizes `postgres://` and `postgresql://` URLs to `postgresql+psycopg://`.

### Step 1: Seed the Cloud Database (First Time)
Either:
- **Seed directly from your machine/CI** before deploying the container:
  ```bash
  export DATABASE_URL="postgresql+psycopg://user:password@cloud-db-host:5432/nifty500_screener?sslmode=require"
  python migrate_to_postgres.py --verify
  ```
- **Or let the container auto-seed on first boot** by keeping `PG_AUTO_SEED=1` (uses the CSV files baked into `/app` in the Docker image). Once seeded, set `PG_AUTO_SEED=0` to skip the startup check.

### Step 2: Run the Container Against the Cloud Database

#### Option A: Standalone Docker Container (`Dockerfile`)
No local CSV bind mounts are needed at runtime:
```bash
docker build -t nifty-500-screener:latest .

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
PG_AUTO_SEED=0
GOOGLE_API_KEY=your-google-api-key
ENABLE_DAILY_UPDATE=1
ENABLE_NEWS_SCHEDULER=1
RELOAD_TOKEN=change-to-random-secret
WEB_WORKERS=1
WEB_THREADS=8
WEB_TIMEOUT=120
```

#### Option B: Using Docker Compose Without the Bundled `postgres` Container
Set `DOCKER_DATABASE_URL` in `.env` to your cloud Postgres URL, then start only the `screener` service:
```bash
docker compose up --build -d --no-deps screener
```

#### Option C: PostgreSQL Running on the Same Linux Host (Outside Docker)
If Postgres runs directly on the server host rather than in a container or managed cloud service:
1. Pass `host.docker.internal` in `DATABASE_URL` and add `--add-host=host.docker.internal:host-gateway` to `docker run` (or `extra_hosts: ["host.docker.internal:host-gateway"]` in `docker-compose.yml`).
2. Configure PostgreSQL `postgresql.conf` (`listen_addresses`) and `pg_hba.conf` + host firewall to allow connections from the Docker bridge subnet on port `5432`.

---

## Production & Security Checklist

- **Keep `WEB_WORKERS=1`** (scale concurrency with `WEB_THREADS=8`): in-memory caches cleared by `POST /api/reload` and the background `NewsScheduler` run per worker process.
- **Protect `/api/reload`**: Set `RELOAD_TOKEN` in your server `.env` and send it in the `X-Reload-Token` header when triggering reloads.
- **Reverse Proxy & Ports**: Behind Nginx/Caddy/Traefik, bind `-p 127.0.0.1:5000:5000` instead of exposing port `5000` directly, and do not expose port `5432` publicly when using the bundled Compose `postgres` service.
- **SSL for Cloud Postgres**: Include `?sslmode=require` (or provider-required CA parameters) in `DATABASE_URL`.
