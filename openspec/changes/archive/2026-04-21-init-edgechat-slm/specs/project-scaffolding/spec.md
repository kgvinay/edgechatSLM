## ADDED Requirements

### Requirement: Project directory structure
The system SHALL follow a standardized directory layout with dedicated folders for: `configs/` (Hydra configs), `src/` (source code), `tests/` (test suite), `docker/` (container definitions), `scripts/` (utility scripts), and `docs/` (documentation). A `pyproject.toml` SHALL define project metadata, dependencies, and tool configurations.

#### Scenario: Verify project layout
- **WHEN** the project is initialized
- **THEN** directories `configs/`, `src/`, `tests/`, `docker/`, `scripts/` SHALL exist and `pyproject.toml` SHALL be present at the project root

#### Scenario: Install project as editable package
- **WHEN** `pip install -e .` is run from the project root
- **THEN** the package SHALL be installable and importable as `edgechat`

### Requirement: Hydra-based configuration management
The system SHALL use Hydra with OmegaConf for hierarchical configuration composition. Configs MUST be organized into groups: `model/`, `training/`, `serving/`, `data/`, and `observability/`. Each group SHALL have a default config and support overrides via CLI or environment variables.

#### Scenario: Compose config from multiple groups
- **WHEN** a training run is launched with `python -m edgechat.train model=1.5b_instruct training=lora data=openhermes`
- **THEN** the system SHALL compose a single config merging all specified group configs with CLI overrides taking precedence

#### Scenario: Override config via environment variable
- **WHEN** the environment variable `EDGECHAT_TRAINING_LR` is set to `0.0001`
- **THEN** the training learning rate config value SHALL be overridden to `0.0001`

### Requirement: Containerization with Docker
The system SHALL provide a multi-stage `Dockerfile` that builds a production image with the model server, and a `docker-compose.yml` for local development that orchestrates the model server with observability stack (Prometheus, Grafana, OpenTelemetry Collector).

#### Scenario: Build production Docker image
- **WHEN** `docker build -t edgechat-slm:latest .` is run
- **THEN** a Docker image SHALL be produced containing the Python runtime, model server code, and required dependencies, with a default entrypoint that starts the inference server

#### Scenario: Run local development stack
- **WHEN** `docker compose up` is run
- **THEN** the model server, Prometheus, Grafana, and OpenTelemetry Collector SHALL all start and be interconnected with the model server's `/metrics` endpoint scrapeable by Prometheus

### Requirement: Testing infrastructure
The system SHALL include unit, integration, and end-to-end test suites. Tests MUST be runnable via `pytest` with appropriate markers (`unit`, `integration`, `e2e`). CI MUST run unit tests on every push and integration/e2e tests on merge to main.

#### Scenario: Run unit tests
- **WHEN** `pytest -m unit` is executed
- **THEN** all tests marked as `unit` SHALL run without requiring GPU access or external services

#### Scenario: Run integration tests
- **WHEN** `pytest -m integration` is executed with GPU access
- **THEN** tests SHALL validate model loading, inference, and serving endpoints end-to-end

### Requirement: CI/CD pipeline definitions
The system SHALL provide GitHub Actions workflow files for: lint + unit tests (on push), integration tests (on PR to main), and model training + deployment (on manual trigger or config change). Workflows MUST use environment secrets for API keys and registry credentials.

#### Scenario: Push triggers CI pipeline
- **WHEN** code is pushed to any branch
- **THEN** the CI pipeline SHALL run linting (ruff/isort) and unit tests, and report pass/fail status

#### Scenario: Manual deployment trigger
- **WHEN** a GitHub Actions workflow dispatch is triggered with a model version
- **THEN** the pipeline SHALL deploy the specified model version to the target environment