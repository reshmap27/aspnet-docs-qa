# aspnet-docs-qa

[![CI](https://github.com/reshmap27/aspnet-docs-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/reshmap27/aspnet-docs-qa/actions/workflows/ci.yml)

**A question-answering API over the official ASP.NET Core documentation. Every answer cites the docs page it came from, and every quote is checked word for word against the source.**

Ask *"How do I add CORS in ASP.NET Core?"* and get a short answer, links to the exact Microsoft Learn pages, and the sentences it relied on, each marked `verified: true` or `false`.

Built as a 12-week AI engineering project by a C#/.NET backend engineer: a retrieval-augmented generation (RAG) service in Python, packaged with Docker, run on Kubernetes, tested in CI and traced with OpenTelemetry.

---

## Highlights

- **Grounded answers with checked citations.** The model may answer only from the retrieved doc chunks. It must quote them, and the API checks every quote against the source text before returning it.
- **Measured, not guessed.** A 30-question test set scores retrieval (hit rate, MRR) and answers (facts, citation accuracy), so every change is compared with numbers.
- **Several search strategies, compared.** Plain vector search, Chroma, hybrid (vector + BM25 keywords) and Gemini re-ranking. Each is switchable by one setting.
- **Production habits.** Retries with back-off when the model is busy, timeouts, structured JSON output, token and cost logging per request, and streaming responses.
- **Tested and traced.** 19 pytest tests run on every pull request in GitHub Actions without calling the model, and every request can be traced step by step (search, model call, citation check) in Jaeger.
- **Runs anywhere.** A Docker image and Docker Compose file, plus Kubernetes manifests with 2 to 5 replicas, health probes, resource limits, autoscaling, a Secret and a ConfigMap.

## Results

On 30 hand-written questions about ASP.NET Core fundamentals ([`eval/questions.jsonl`](eval/questions.jsonl), scores in [`eval/results/`](eval/results)):

| Search mode | Right page in top 5 | MRR (rank of the right page) | Facts in answer | Citations correct |
|---|---|---|---|---|
| Vector | 100% | 0.91 | 86% | 98% |
| Chroma (same vectors, about 93x faster) | 100% | 0.91 | - | - |
| Hybrid (vector + BM25) | 100% | 0.89 | - | - |
| **Re-rank (hybrid + Gemini)** | **100%** | **0.94** | **92%** | **99%** |

Re-ranking gives the best quality but costs one extra model call per question. The running service uses Chroma by default, for speed and to stay within the free tier.

## How it works

```mermaid
flowchart LR
    subgraph once["Done once: prepare the docs"]
        A[ASP.NET Core docs<br/>Markdown pages] --> B[load_docs.py<br/>clean text]
        B --> C[chunk_docs.py<br/>1,854 chunks]
        C --> D[embed_chunks.py<br/>768-number embeddings]
        D --> E[(Chroma<br/>vector database)]
    end
    subgraph ask["Every question"]
        Q[POST /ask] --> S[search.py<br/>find the top 5 chunks]
        S --> G[Gemini<br/>answers only from them]
        G --> V[check each quote<br/>against the source]
        V --> R[answer + verified citations]
    end
    E -.-> S
```

Example response (shortened):

```json
{
  "answer": "Routes can be CORS enabled using CORS policies, declared with the [EnableCors] attribute or the RequireCors method.",
  "found_in_sources": true,
  "citations": [
    {
      "source": 1,
      "url": "https://learn.microsoft.com/aspnet/core/fundamentals/minimal-apis",
      "quote": "Routes can be CORS enabled using CORS policies.",
      "verified": true
    }
  ],
  "input_tokens": 1109,
  "output_tokens": 158
}
```

## Tech stack

| Area | Tools |
|---|---|
| API | Python 3.13, FastAPI, Uvicorn, Pydantic |
| Models | Google Gemini: `gemini-3.5-flash-lite` for answers, `gemini-embedding-001` for embeddings (google-genai SDK) |
| Search | Chroma, BM25 (rank-bm25), Gemini re-ranking |
| Reliability | tenacity retries, timeouts, JSON schema output |
| Containers | Docker, Docker Compose |
| Testing and CI | pytest, FastAPI TestClient, GitHub Actions, GitHub Container Registry |
| Observability | OpenTelemetry tracing, Jaeger |
| Orchestration | Kubernetes (Docker Desktop): Deployment, Service, HorizontalPodAutoscaler, Secret, ConfigMap, metrics-server |

## API

| Endpoint | What it does |
|---|---|
| `GET /` | Health check, used by the Kubernetes probes |
| `POST /ask` | `{"question": "..."}` → answer, citations and token counts |
| `POST /ask/stream` | The answer as plain text, streamed piece by piece, then the list of sources |
| `GET /docs` | Interactive API page (Swagger UI) |

## Run it

You need Python 3.13 and a Gemini API key from Google AI Studio (the free tier is enough).

### 1. Prepare the docs (once)

The `data/` folder is not in Git, so build it first:

```bash
git clone --depth 1 https://github.com/dotnet/AspNetCore.Docs ~/projects/aspnetcore-docs-source
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key-here" > .env
python embed_chunks.py     # reads and chunks the docs, then embeds them (about 20 min on the free tier)
python vector_store.py     # builds the Chroma database (no model calls)
```

### 2a. Run locally

```bash
SEARCH_MODE=chroma uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /ask`.

### 2b. Run with Docker

```bash
docker compose up -d --build   # builds the image and starts the API on port 8000, plus Jaeger
docker compose logs            # see requests, tokens and time per answer
docker compose down
```

The API key is passed in at start-up from `.env`. It is never copied into the image.

Every push to `main` also publishes the image to the GitHub Container Registry. That image holds the code but not the docs data, so mount your own `data/` folder:

```bash
docker run -p 8000:8000 --env-file .env -e SEARCH_MODE=chroma -v "$PWD/data:/app/data" ghcr.io/reshmap27/aspnet-docs-qa:latest
```

### 2c. Run on Kubernetes (Docker Desktop)

Turn on Kubernetes in Docker Desktop settings, build the image with `docker compose build`, then:

```bash
kubectl create secret generic gemini-key --from-env-file=.env
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system --type=json -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
kubectl apply -f k8s/
kubectl get pods
kubectl get hpa docs-qa
```

The `--kubelet-insecure-tls` patch is only for a local Docker Desktop cluster, never for a real one.

| File | What it sets up |
|---|---|
| [`k8s/deployment.yaml`](k8s/deployment.yaml) | The API Pods: image, CPU and memory requests, a memory limit, readiness and liveness probes on `GET /`, the key from the Secret and settings from the ConfigMap |
| [`k8s/service.yaml`](k8s/service.yaml) | One front door on `localhost:8000` that spreads requests across the Pods |
| [`k8s/hpa.yaml`](k8s/hpa.yaml) | Autoscaling between 2 and 5 Pods at 50% average CPU |
| [`k8s/configmap.yaml`](k8s/configmap.yaml) | Non-secret settings: `SEARCH_MODE=chroma` |

Tested locally: a deleted Pod is replaced in about 2 seconds, updates roll out with no downtime, and a load test scaled the API from 2 to 5 Pods and back.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

The tests replace search and Gemini with small fakes, so they need no API key, no `data/` folder and no network. GitHub Actions runs them on every pull request ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), then checks that the Docker image builds.

### See a trace of each request

`docker compose up` also starts Jaeger, a free trace viewer. Ask a question, then open http://localhost:16686, pick the service `docs-qa` and open the latest trace. It shows one bar per step:

```
POST /ask           41.0 s
  search             0.2 s
  gemini            40.8 s   (the free tier said "busy" once, then the retry worked)
  check_citations    0.0 s
```

To trace when running locally, start Jaeger with `docker compose up -d jaeger` and run the API with `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. Tracing is off when that variable is not set.

### Measure quality

```bash
python run_eval.py --mode chroma --retrieval-only   # search scores only, no answer calls
python run_eval.py --mode rerank                    # search + answers + citation checks
```

## Project files

| File | Role |
|---|---|
| `main.py` | The FastAPI service: `/ask`, `/ask/stream`, prompt, retries, citation check, cost log |
| `tracing.py` | OpenTelemetry setup: one span per step, sent to Jaeger when switched on |
| `tests/`, `pytest.ini`, `requirements-dev.txt` | The automated tests (no model calls) |
| `.github/workflows/ci.yml` | GitHub Actions: tests, image build, publish to the GitHub Container Registry |
| `load_docs.py`, `chunk_docs.py` | Read the docs and cut them into chunks |
| `embed_chunks.py`, `vector_store.py` | Embed the chunks and store them in Chroma |
| `search.py`, `hybrid.py`, `rerank.py` | The search modes |
| `run_eval.py`, `eval/` | The 30-question test set and saved scores |
| `hello_llm.py`, `stream_demo.py`, `json_demo.py`, `rag_demo.py`, `embed_test.py` | Small learning scripts from the early steps |
| `Dockerfile`, `.dockerignore`, `compose.yaml` | Container build and run (the API plus Jaeger) |
| `k8s/` | Kubernetes manifests |

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | FastAPI service around Gemini: streaming, JSON output, retries, cost logging | Done |
| 2 | RAG: chunking, embeddings, Chroma, hybrid search, re-ranking, evaluation | Done |
| 3 | Docker image and Docker Compose | Done |
| 4 | Kubernetes: replicas, probes, resources, autoscaling, Secret, ConfigMap | Done |
| 5 | Automated tests, GitHub Actions CI, image on GitHub Container Registry, OpenTelemetry tracing | Done |
| Later | Port the finished service to C# and ASP.NET Core | Planned |

## License

[MIT](LICENSE)
