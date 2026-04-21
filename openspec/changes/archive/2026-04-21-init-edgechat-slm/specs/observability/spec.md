## ADDED Requirements

### Requirement: Prometheus metrics endpoint
The system SHALL expose a GET `/metrics` endpoint in Prometheus exposition format. The endpoint MUST serve at minimum: request latency histograms (TTFT, TTLT), request throughput counters, batch utilization gauges, GPU memory utilization gauges, and KV-cache utilization gauges.

#### Scenario: Scrape metrics in Prometheus format
- **WHEN** Prometheus scrapes the `/metrics` endpoint
- **THEN** the response SHALL be valid Prometheus exposition format text containing `chat_completions_request_duration_seconds`, `chat_completions_tokens_total`, `vllm_gpu_cache utilization`, and `vllm_prefix_cache_hit_rate` metrics

#### Scenario: Metrics reflect live traffic
- **WHEN** 10 chat completion requests are sent
- **THEN** the `/metrics` endpoint SHALL reflect 10 requests in the request counter and updated latency histogram buckets

### Requirement: Structured JSON logging
The system SHALL emit structured JSON logs with configurable severity levels. Each log entry MUST include: timestamp, level, message, and contextual fields (request_id, model, method, path). Logs SHALL be written to stdout for container capture.

#### Scenario: Log entry format
- **WHEN** the inference server processes a request
- **THEN** a structured JSON log entry SHALL be emitted containing `timestamp`, `level`, `message`, `request_id`, `model`, and `duration_ms` fields

#### Scenario: Configure log level
- **WHEN** the `LOG_LEVEL` environment variable is set to `WARNING`
- **THEN** the system SHALL only emit log entries at WARNING level and above

### Requirement: Distributed tracing with OpenTelemetry
The system SHALL emit OpenTelemetry traces for each request spanning tokenization, queueing, prefill, and decode phases. Traces MUST be exportable via OTLP to a configurable collector endpoint.

#### Scenario: Trace a complete request
- **WHEN** a chat completion request is processed from tokenization through decode
- **THEN** an OpenTelemetry trace SHALL be emitted containing spans for `tokenize`, `queue`, `prefill`, and `decode` with parent-child relationships and timing information

#### Scenario: Configure OTLP exporter endpoint
- **WHEN** the `OTEL_EXPORTER_OTLP_ENDPOINT` environment variable is set
- **THEN** the system SHALL export traces to that endpoint using the OTLP protocol

### Requirement: Request-level metric correlation
The system SHALL include a `request_id` field in all metrics, logs, and traces for a given request, enabling cross-signal correlation between Prometheus metrics, JSON logs, and OpenTelemetry traces.

#### Scenario: Correlate metrics, logs, and traces
- **WHEN** a request with `request_id: "abc123"` is processed
- **THEN** the Prometheus metric labels, JSON log entries, and OpenTelemetry trace attributes for that request SHALL all contain `request_id: "abc123"`