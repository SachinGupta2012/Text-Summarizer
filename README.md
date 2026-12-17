# DocuSense — AI Document Summarizer

DocuSense is an end-to-end abstractive summarization application for pasted text and uploaded documents. It combines a production web interface, a stateless document-processing API, selective OCR, and a fine-tuned Qwen3 model to produce paragraph or bullet-point summaries at five configurable length levels.

The deployed model is **Qwen/Qwen3-4B-Instruct-2507 with the evaluated DocuSense QLoRA adapter v2**. The application exposes generation and quality metadata so users can see how a result was produced instead of receiving an unexplained block of text.

## Live application

- **Web application:** [text-summarizer-six-gold.vercel.app](https://text-summarizer-six-gold.vercel.app)
- **API readiness:** [AWS Lambda health endpoint](https://bqrtkibv4vebbishps3sz4z74e0vrudh.lambda-url.ap-south-1.on.aws/health/ready)
- **Model service:** Private Hugging Face Space backed by ZeroGPU

ZeroGPU is an on-demand shared service, so the first request after an idle period can take longer and availability is subject to the Space owner's quota.

## What the application does

- Summarizes pasted text or uploaded **PDF, DOCX, TXT, and Markdown** files.
- Produces **paragraph** or **bullet-point** output.
- Provides five length settings, from very short to comprehensive.
- Accepts an optional focus instruction to emphasize relevant source content.
- Extracts source-grounded keywords.
- Uses page-aware parsing and selective OCR for low-quality PDF pages.
- Reports source tokens, generated tokens, chunking, target length, coverage, repair status, and extraction warnings.
- Keeps document processing stateless: uploaded files and extracted text are not stored.
- Verifies the deployed adapter identity before returning a model response.

## System architecture

```mermaid
flowchart LR
    U[Browser] --> W[Next.js web app<br/>Vercel]
    W --> A[FastAPI API<br/>AWS Lambda]
    A --> P[Document parser<br/>PyMuPDF, Tesseract, DOCX]
    A --> H[Hugging Face Space<br/>ZeroGPU]
    H --> M[Qwen3-4B-Instruct<br/>DocuSense QLoRA adapter v2]
    M --> A
    A --> W
```

The browser never receives the Hugging Face token. The Next.js application calls the FastAPI backend, which validates input, extracts document text in memory, invokes the private model service, validates its response, and returns a typed result to the frontend.

## Model and evaluation

### Training data

The preprocessing pipeline sampled **41,036 supervised fine-tuning examples** from 356,716 eligible records across five summarization domains:

- BillSum
- CNN/DailyMail
- GovReport
- QMSum
- TweetSumm

The constructed set contains 33,841 training, 2,599 validation, 3,596 test, and 1,000 held-out `ca_test` examples. Dataset gates reported no sequence-limit violations, duplicate record/example IDs, or cross-split leakage.

### Fine-tuning

The model was trained with QLoRA rather than full-parameter fine-tuning:

| Item                        |              Recorded value |
| --------------------------- | --------------------------: |
| Foundation model            | Qwen/Qwen3-4B-Instruct-2507 |
| Trainable parameters        |                  33,030,144 |
| Trainable fraction          |                      1.475% |
| Pilot training records      |                       4,000 |
| Validation records          |                         100 |
| Optimizer steps             |                         250 |
| Initial validation loss     |                      3.5297 |
| Final validation loss       |                      1.6347 |
| Peak GPU memory per process |                   13.14 GiB |
| Training hardware           |         2 × NVIDIA Tesla T4 |

The first evaluated adapter improved the paired 500-record benchmark over the untouched model by **+0.0837 ROUGE-1**, **+0.0769 ROUGE-2**, **+0.1062 ROUGE-L**, and **+0.1696 BERTScore F1**.

The corrective adapter v2 was then evaluated on targeted factual, numerical, format, length, and retention cases before packaging:

| Acceptance metric            | Result |
| ---------------------------- | -----: |
| Binding accuracy             |  99.5% |
| Frozen-case binding accuracy |  95.0% |
| Numeric precision            |   100% |
| Format adherence             |   100% |
| Length adherence             |  96.0% |
| Mean ROUGE-L F1              | 0.6673 |

These are results from the project's fixed evaluation sets, not guarantees for arbitrary documents. The packaged v2 adapter also passed identity, clean-reload, and non-empty generation gates before deployment.

## Supported inputs and limits

The public deployment intentionally uses bounded limits so document processing fits within a serverless request:

| Input          | Limit                 |
| -------------- | --------------------- |
| Pasted text    | 50–100,000 characters |
| Uploaded file  | PDF, DOCX, TXT, or MD |
| Upload size    | 4 MiB                 |
| PDF length     | 10 pages              |
| Optional focus | 2,000 characters      |
| Summary length | Levels 1–5            |

PDF text is extracted page by page. Pages with poor embedded text are rendered in memory and sent through English Tesseract OCR; the better extraction is retained. Scanned or damaged pages can still produce warnings when reliable text cannot be recovered.

## Technology stack

| Layer               | Technology                                                     |
| ------------------- | -------------------------------------------------------------- |
| Frontend            | Next.js 16, React 19, TypeScript, Vitest, Testing Library      |
| Backend             | FastAPI, Pydantic, Python 3.11, Uvicorn                        |
| Document processing | PyMuPDF, python-docx, Pillow, Tesseract OCR                    |
| ML                  | PyTorch, Transformers, PEFT/QLoRA, Accelerate, bitsandbytes    |
| Model hosting       | Hugging Face Spaces with ZeroGPU                               |
| API hosting         | AWS Lambda container image, ECR, SAM/CloudFormation            |
| Web hosting         | Vercel                                                         |
| Local runtime       | Docker Compose                                                 |
| CI/CD               | GitHub Actions, AWS OIDC, Ruff, mypy, pytest, ESLint, Prettier |

## Repository structure

```text
frontend/                    Next.js application and frontend tests
backend/                     FastAPI service, parsers, contracts, and API tests
backend/huggingface-space/   ZeroGPU inference application and deployment files
ml/                          Preprocessing, training, evaluation, and packaging code
infrastructure/aws/          AWS SAM template and Lambda infrastructure
.github/workflows/           CI and production deployment workflows
scripts/                     Local validation utilities
docs/                        Architecture and engineering records
compose.yaml                 Local full-stack environment
```

## Run locally

### Prerequisites

- Docker Desktop with Docker Compose
- Git
- A Hugging Face token with read/inference access to the private Space

### Start the application

```powershell
git clone https://github.com/SachinGupta2012/Text-Summarizer.git
Set-Location Text-Summarizer
Copy-Item .env.example .env
```

Set `HF_TOKEN` in `.env`, then start both services:

```powershell
docker compose up --build
```

Open:

- Frontend: <http://localhost:3000>
- OpenAPI documentation: <http://localhost:8000/docs>
- API readiness: <http://localhost:8000/health/ready>

Stop the stack with:

```powershell
docker compose down
```

Do not commit `.env` or a Hugging Face token. The checked-in [`.env.example`](.env.example) documents all supported configuration values.

## API

### Health endpoints

```text
GET /health/live
GET /health/ready
```

### Summarize pasted text

```http
POST /v1/summaries
Content-Type: application/json
```

```json
{
  "text": "Source text containing at least 50 characters...",
  "focus": "Optional topics to emphasize",
  "mode": "paragraph",
  "length": 3
}
```

`mode` accepts `paragraph` or `bullet_points`; `length` accepts an integer from 1 to 5.

Example:

```bash
curl --request POST http://localhost:8000/v1/summaries \
  --header "Content-Type: application/json" \
  --data '{"text":"Your source text containing at least fifty characters goes here.","mode":"paragraph","length":3}'
```

### Summarize a file

```http
POST /v1/summaries/file
Content-Type: multipart/form-data
```

The multipart fields are `file`, `focus`, `mode`, and `length`.

```bash
curl --request POST http://localhost:8000/v1/summaries/file \
  --form "file=@document.pdf" \
  --form "mode=bullet_points" \
  --form "length=4"
```

## Development and validation

Install the pinned Python and JavaScript dependencies:

```powershell
uv sync --frozen --all-packages --group dev
pnpm install --frozen-lockfile
```

Run the same project checks used by CI:

```powershell
./scripts/validate.ps1
```

The validation pipeline checks Python formatting, linting, strict typing, tests and coverage; frontend formatting, linting, typing, tests and production build; and the Docker Compose configuration. CI also builds and smoke-tests the backend container.

## Deployment

Production is split into three independently deployable services:

1. **Model service:** the packaged adapter and inference application run in a private Hugging Face ZeroGPU Space.
2. **Backend:** GitHub Actions builds the Lambda container and deploys it with AWS SAM. The stack creates the ECR repository, Lambda function, public function URL, runtime IAM role, and a 14-day CloudWatch log group.
3. **Frontend:** Vercel builds the Next.js application with the Lambda function URL configured as `NEXT_PUBLIC_API_URL` and `API_INTERNAL_URL`.

The AWS workflow uses GitHub OIDC instead of stored AWS access keys. Production secrets are supplied through protected deployment environments and are never baked into the frontend bundle.

## Privacy, security, and operational behavior

- Uploaded documents and extracted text are processed in memory and are not written to application storage.
- The project does not require a database or S3 bucket for user documents.
- The Hugging Face credential remains server-side.
- CORS is restricted to the configured frontend origin.
- Upload size, extracted text, expanded DOCX, page count, parsing time, and inference time are bounded.
- The backend validates remote response types, generation metadata, and the expected adapter SHA-256.
- Containers run with `no-new-privileges`, bounded memory, health checks, and rotated local logs.

## Known limitations

- ZeroGPU can introduce cold-start delays, queueing, or quota-related unavailability.
- OCR is configured for English and cannot guarantee recovery from every scan or corrupted page.
- The public serverless deployment supports documents up to 10 PDF pages and 4 MiB; larger workloads require a different compute profile or asynchronous processing.
- Summaries can omit nuance or reproduce errors present in source material. Important legal, medical, financial, or safety decisions should be checked against the original document.
