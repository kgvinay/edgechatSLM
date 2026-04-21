## ADDED Requirements

### Requirement: Data ingestion and processing pipeline
The system SHALL provide a configurable data pipeline that downloads, validates, tokenizes, and packages instruct fine-tuning datasets into training-ready format. The pipeline MUST support dataset versioning via DVC or equivalent.

#### Scenario: Process an instruct dataset
- **WHEN** a dataset config (e.g., `openhermes-2.5`) is provided to the data pipeline
- **THEN** the system SHALL download the dataset, validate schema (messages with role/content), tokenize using the model's tokenizer, and write output as sharded tokenized files ready for training

#### Scenario: Dataset schema validation failure
- **WHEN** a dataset contains messages missing the `role` or `content` fields
- **THEN** the system SHALL log a warning, skip invalid entries, and report the count of skipped entries

#### Scenario: Dataset versioning
- **WHEN** a data processing run completes successfully
- **THEN** the system SHALL create a DVC-tracked version tag and push metadata (hash, sample count, source URL) to the experiment tracker

### Requirement: Training and fine-tuning orchestration
The system SHALL provide a Hydra-configurable training pipeline that supports full fine-tuning and LoRA-based parameter-efficient fine-tuning (PEFT). Training MUST log all hyperparameters, metrics, and checkpoints to MLflow.

#### Scenario: Full fine-tuning run
- **WHEN** a training config specifies `method: full` with appropriate hyperparameters
- **THEN** the system SHALL train all model parameters, log loss/learning rate per step to MLflow, and save checkpoints at configured intervals to the artifact store

#### Scenario: LoRA fine-tuning run
- **WHEN** a training config specifies `method: lora` with rank, alpha, and target modules
- **THEN** the system SHALL train only the LoRA adapters, log all LoRA-relevant hyperparameters to MLflow, and save the adapter weights separately from the base model

#### Scenario: Training interruption and resume
- **WHEN** a training run is interrupted and restarted with the same config and a checkpoint path
- **THEN** the system SHALL resume training from the specified checkpoint, restoring optimizer state, scheduler state, and random seed state

### Requirement: Model evaluation harness
The system SHALL provide an evaluation pipeline that runs standardized benchmarks (e.g., MMLU, HumanEval, GSM8K) and chat-specific evals against a model checkpoint. Results MUST be logged to MLflow with tracked dataset and model version.

#### Scenario: Run benchmark evaluation
- **WHEN** an evaluation config specifies benchmarks and a model checkpoint
- **THEN** the system SHALL run each benchmark, compute metrics, and log results (scores per benchmark) to MLflow under the corresponding model version

#### Scenario: Compare model versions
- **WHEN** two or more model versions are evaluated with the same benchmark suite
- **THEN** the system SHALL produce a comparison report showing delta metrics between versions

### Requirement: Model registry and staged deployment
The system SHALL integrate with MLflow Model Registry to register trained models, transition them through stages (none → staging → production), and trigger deployment pipelines on stage transitions.

#### Scenario: Register a trained model
- **WHEN** a training run completes with a satisfactory evaluation score
- **THEN** the system SHALL register the model in MLflow Model Registry with version, metrics, and artifact URI

#### Scenario: Promote model to staging
- **WHEN** a model is transitioned to `staging` in the registry
- **THEN** the system SHALL trigger the deployment pipeline to deploy the model to the staging environment

#### Scenario: Promote model to production
- **WHEN** a model is transitioned to `production` in the registry
- **THEN** the system SHALL trigger the deployment pipeline with a rolling update strategy, verify health checks pass, and roll back on failure

### Requirement: CI/CD pipeline for training and serving
The system SHALL provide CI/CD pipelines (GitHub Actions or equivalent) for automated training, evaluation, and deployment. Pipelines MUST be triggered by code changes, config changes, or manual approval.

#### Scenario: Trigger training pipeline on config change
- **WHEN** a change to `configs/training/` is pushed to the main branch
- **THEN** the CI/CD pipeline SHALL trigger a training run with the updated config

#### Scenario: Deploy only after evaluation gates
- **WHEN** a training pipeline completes
- **THEN** the pipeline SHALL only proceed to deployment if the evaluation score meets or exceeds the configured threshold