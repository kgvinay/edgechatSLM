## ADDED Requirements

### Requirement: OpenAI-compatible chat completions endpoint
The system SHALL expose a POST `/v1/chat/completions` endpoint that accepts messages in OpenAI chat format, forwards them to the model, and returns completions in OpenAI-compatible JSON format. The endpoint MUST support both streaming and non-streaming responses.

#### Scenario: Non-streaming chat completion
- **WHEN** a POST request is sent to `/v1/chat/completions` with `stream: false` and a valid messages array
- **THEN** the system SHALL return a JSON response with `id`, `object`, `created`, `model`, `choices` (containing `message` with `role` and `content`), and `usage` fields matching the OpenAI response schema

#### Scenario: Streaming chat completion
- **WHEN** a POST request is sent to `/v1/chat/completions` with `stream: true`
- **THEN** the system SHALL return a stream of Server-Sent Events (SSE) chunks, each containing a delta with partial content, and terminate with a `data: [DONE]` event

#### Scenario: Invalid request body
- **WHEN** a POST request is sent with missing required fields or invalid message format
- **THEN** the system SHALL return a 422 error with a descriptive JSON body identifying the validation error

### Requirement: Model list endpoint
The system SHALL expose a GET `/v1/models` endpoint that returns metadata about the currently served model.

#### Scenario: List available models
- **WHEN** a GET request is sent to `/v1/models`
- **THEN** the system SHALL return a JSON response with a `data` array containing at least one model object with `id`, `object`, `created`, and `owned_by` fields

### Requirement: Continuous batching for concurrent requests
The system SHALL use continuous batching (iteration-level scheduling) to process multiple requests concurrently without waiting for entire batches to complete. This MUST integrate with vLLM's batching engine.

#### Scenario: Handle concurrent requests simultaneously
- **WHEN** multiple chat completion requests arrive within the same iteration window
- **THEN** the system SHALL process them together in a single batch, and each request SHALL receive its complete response independently without blocking on others

#### Scenario: New request joins active batch
- **WHEN** a new request arrives while other requests are actively decoding
- **THEN** the system SHALL admit the new request into the next iteration without waiting for existing requests to finish

### Requirement: KV-cache management with PagedAttention
The system SHALL use PagedAttention for KV-cache memory management, enabling efficient memory utilization across concurrent sequences. Configuration MUST expose `gpu_memory_utilization` and `max_model_len` parameters.

#### Scenario: Configure GPU memory utilization
- **WHEN** `gpu_memory_utilization` is set to a value between 0.0 and 1.0
- **THEN** the system SHALL allocate that fraction of available GPU memory for the KV-cache, reserving the rest for model weights and activations

#### Scenario: Enforce maximum model length
- **WHEN** a request's prompt plus max_tokens exceeds `max_model_len`
- **THEN** the system SHALL return an error indicating the request exceeds the configured maximum sequence length

### Requirement: Health and readiness probes
The system SHALL expose a GET `/health` endpoint returning HTTP 200 when the server is ready, and a GET `/readiness` endpoint that returns HTTP 200 only when the model is loaded and ready to serve requests.

#### Scenario: Health check on running server
- **WHEN** a GET request is sent to `/health`
- **THEN** the system SHALL return HTTP 200 with `{"status": "ok"}`

#### Scenario: Readiness check before model load
- **WHEN** a GET request is sent to `/readiness` before the model is fully loaded
- **THEN** the system SHALL return HTTP 503 with `{"status": "not_ready"}`

#### Scenario: Readiness check after model load
- **WHEN** a GET request is sent to `/readiness` after the model is loaded and ready
- **THEN** the system SHALL return HTTP 200 with `{"status": "ready"}`