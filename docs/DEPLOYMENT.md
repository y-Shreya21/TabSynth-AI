# TabSynth AI Deployment & Infrastructure Guide

This guide covers deployment strategies for **TabSynth AI**, contrasting local development on Apple Silicon with containerized production deployment.

---

## 1. Local Development (macOS Apple Silicon M4)

For maximum training and sampling throughput during local development, run natively on macOS to leverage Apple Metal Performance Shaders (MPS):

### Prerequisites
- macOS 14+ (Darwin 23+)
- Python 3.11
- Apple Silicon (M1/M2/M3/M4)

### Native Setup
```bash
# 1. Clone repository
git clone https://github.com/y-Shreya21/TabSynth-AI.git
cd TabSynth-AI

# 2. Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# 3. Install package with full dependencies
pip install --upgrade pip setuptools wheel
pip install -e ".[full]"

# 4. Verify MPS acceleration
python -c "import torch; print('MPS Available:', torch.backends.mps.is_available())"
```

### Starting Services Locally
In separate terminal tabs:
```bash
# Terminal 1: FastAPI REST Service (Port 8000)
make run-api

# Terminal 2: Streamlit Dashboard (Port 8501)
make run-app
```

---

## 2. Containerized Deployment (Docker & Docker Compose)

Docker is the recommended deployment method for cloud instances (AWS EC2, GCP Compute Engine, Kubernetes) or staging servers.

> [!IMPORTANT]
> **macOS Docker Limitation:**  
> When running Docker on macOS, containers execute inside a Linux virtual machine. Apple MPS GPU acceleration is **not** accessible inside Linux containers on macOS. On macOS, the Docker container automatically defaults to multi-threaded CPU execution. On Linux hosts equipped with NVIDIA GPUs, PyTorch CUDA acceleration is supported by configuring the NVIDIA Container Toolkit.

### Building and Running with Docker Compose
```bash
# 1. Build container image
docker compose build

# 2. Launch FastAPI backend and Streamlit dashboard
docker compose up -d

# 3. Inspect container logs
docker compose logs -f

# 4. Verify health status
curl -f http://localhost:8000/health
```

### Accessing Endpoints
- **Streamlit Dashboard**: `http://localhost:8501`
- **FastAPI REST API**: `http://localhost:8000`
- **Interactive OpenAPI Documentation**: `http://localhost:8000/docs`

### Persistent Volumes
The `docker-compose.yml` mounts local host directories into `/app`:
- `./data:/app/data`: Uploaded datasets and SQLite database (`tabsynth.db`).
- `./checkpoints:/app/checkpoints`: Serialized PyTorch model weights.
- `./experiments/results:/app/experiments/results`: Serialized benchmark JSON reports.

### Stopping Services
```bash
docker compose down
```

---

## 3. Hybrid Deployment (Vercel Frontend + Fly.io API)

The Vercel project root is `web/`, a lightweight Next.js overview dashboard. Keep the FastAPI and PyTorch workloads on Fly.io; the full Python application exceeds Vercel's 500 MB function bundle limit. The Streamlit dashboard remains available for local/Docker deployments.

### Deploy the API to Fly.io
Install `flyctl`, choose a unique app name and region, and set the matching app name in `fly.toml`:

```bash
fly auth login
fly apps create <unique-api-name>
fly volumes create tabsynth_data --region <region> --size 20 --app <unique-api-name>
```

Generate a strong API key and configure the same value as a Fly secret and a Vercel environment variable. Do not commit the key:

```bash
fly secrets set TABSYNTH_API_KEY=<strong-random-key> --app <unique-api-name>
fly deploy --config fly.toml --app <unique-api-name> --wait-timeout 10m
fly status --app <unique-api-name>
fly logs --app <unique-api-name>
```

The API health endpoint is public for Fly's health check; all other routes require the `X-API-Key` header. The API key is mandatory in this Fly production configuration. The single Fly Machine uses a persistent `/data` volume for SQLite, datasets, checkpoints, and experiment results. Keep the Machine and volume in the same region. This SQLite deployment is single-instance, not high availability.

### Deploy the overview frontend to Vercel
Create a Vercel project from this repository and set its **Root Directory** to `web`. Configure these server-side environment variables for Production (and Preview if needed):

- `TABSYNTH_API_URL=https://<unique-api-name>.fly.dev`
- `TABSYNTH_API_KEY=<the-same-strong-random-key>`

Then deploy from the `web/` directory:

```bash
npm install
npm run build
vercel --prod
```

The frontend calls the Fly API from the Next.js server, so the API key is not exposed to browser JavaScript and browser CORS is not required. The dashboard currently provides an overview of backend health, datasets, models, and jobs.
