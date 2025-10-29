# Chat Service

Node.js service that orchestrates grounded chat completions by combining evidence from a companion search API with Azure OpenAI chat models. Responses stream over Server-Sent Events (SSE) and always cite supporting sources.

## Features
- Queries an external `/search` service for contextual evidence before every answer.
- Streams assistant tokens to clients via SSE for low-latency UI updates.
- Enforces inline citations (`[Title](URL)`) and computes a confidence score based on coverage and source diversity.
- Provides an optional developer UI at `/local-test` whenever `NODE_ENV=development`.
- Emits structured Fastify logs containing latency, token usage, and citation metadata.

## Requirements
- Node.js >= 20
- Azure OpenAI resource with a deployed chat model (e.g. gpt-4o-mini) and API key.
- Accessible search service that implements `GET /search?q=<query>&topK=<n>` and returns the shape defined in `src/types.ts`.

## Getting Started
1. Install dependencies:
   ```bash
   npm install
   ```
2. Copy the example environment file and fill in the Azure/OpenAI settings (and search service URL if it differs):
   ```bash
   cp .env.example .env
   ```
   Required variables:
   - `AZURE_OPENAI_ENDPOINT` — Azure OpenAI resource URL (no trailing slash).
   - `AZURE_OPENAI_API_KEY` — API key for the deployed model.
   - `AZURE_OPENAI_DEPLOYMENT` — Deployment name of your chat model.

   Optional overrides:
   - `PORT` (default `5070`)
   - `LOG_LEVEL` (default `info`)
   - `SEARCH_BASE_URL` (default `http://localhost:5050`)
   - `AZURE_OPENAI_API_VERSION` (default `2024-02-15-preview`)

3. (Optional) Start or point to the required `/search` service so the chat orchestrator can retrieve evidence.

## Running the Service
- **Development (with auto-reload via ts-node):**
  ```bash
  npm run dev
  ```
  The chat API listens on `http://localhost:5070`. A lightweight test UI is automatically available at `http://localhost:5070/local-test`.

- **Production build:**
  ```bash
  npm run build
  npm start
  ```
  The compiled output lives in `dist/`.

## API
### `POST /chat`
Streaming endpoint that returns SSE events.

**Request body**
```json
{
  "message": "Explain vector search",
  "history": [
    { "role": "user", "content": "Hi there!" },
    { "role": "assistant", "content": "Hello!" }
  ],
  "topN": 6
}
```
- `message` (string, required) — latest user prompt.
- `history` (optional) — prior user/assistant turns; invalid roles are discarded.
- `topN` (optional) — number of search results (clamped to 1–12, default 6).

**Streamed events**
- `{"type":"token","content":"..."}` — individual assistant tokens.
- `{"type":"final","payload":{...}}` — final answer with citations, confidence, latency, and usage.
- `{"type":"error","error":"..."}` — emitted on orchestration or upstream errors.

**Example `curl` session**
```bash
curl -N -H "Content-Type: application/json" \
  -X POST http://localhost:5070/chat \
  -d '{"message":"What is vector search?"}'
```

## Development & Testing
- `npm run lint` — ESLint checks.
- `npm run typecheck` — TypeScript type checking.
- `npm test` — Vitest suite (add tests under `src/` as needed).

Logs default to `info`. Adjust `LOG_LEVEL` for more verbose debugging, and inspect orchestrator behavior in `src/orchestrator.ts`.

## Project Structure
- `src/server.ts` — Fastify host, SSE plumbing, developer UI route.
- `src/config.ts` — Environment parsing and Azure/OpenAI configuration.
- `src/orchestrator.ts` — Search coordination, prompt construction, citation extraction.
- `src/llm/azure.ts` — Azure OpenAI streaming client.
- `src/dev/ui.html` — Simple local testing interface served at `/local-test`.

## Troubleshooting
- **Empty responses:** Verify the `/search` service returns results; otherwise the service replies with “I can’t find that information in our sources…”.
- **Authentication errors:** Confirm the Azure key and deployment are correct and the API version matches your resource.
- **CORS issues:** The server registers `@fastify/cors` with `origin: true`; ensure your client sends appropriate headers and runs on an allowed origin.
