# Privacy-Preserving Federated Swarm Intelligence

Enterprise-Level Data Science and Machine Learning Project.

## Project Overview

A privacy-preserving federated learning framework that trains
neural networks across simulated edge devices without
transmitting raw training datasets.

The framework uses CKKS homomorphic encryption to perform
sample-weighted federated model aggregation on ciphertexts.

## Features

- Non-IID synthetic edge-client datasets.
- PyTorch neural network training.
- Federated Averaging (FedAvg).
- TenSEAL CKKS encrypted aggregation.
- Isolated Docker edge workers.
- Client-side model encryption.
- Separate secret-key process for encrypted Docker execution.
- Dynamic edge-client scaling.
- Automated unit tests and GitHub Actions CI.

## Technology Stack

Python 3.12, PyTorch, NumPy, TenSEAL, Docker Compose,
Git and GitHub Actions.

## Architecture

Global Model
    -> Local Edge Training
    -> Client-Side Encryption
    -> Ciphertext Aggregation
    -> Separate Key Owner
    -> Updated Global Model
    -> Model Evaluation

## Installation

Create a Python 3.12 virtual environment and install:

    python -m pip install -r requirements.txt

Docker Desktop must be running for isolated worker execution.

## Build Docker Images

    docker compose config --quiet
    docker compose build

## Run Unit Tests

    python -m unittest discover -s tests -v

## Compile Source Code

    python -m compileall -q src tests scripts

## Run Encrypted Docker Validation

    python -u -m scripts.validate_midproject_scale --clients 5 --workers 1

The validation script refuses to overwrite an existing final
experiment report. Preserve previous evidence before repeating
an experiment with the same number of clients.

## Latest Validated Results

| Metric | Result |
| --- | --- |
| Unit tests | 35/35 passed |
| Real encrypted Docker clients | 10 |
| Logical encrypted simulation clients | 200 |
| Large-scale training samples | 20000 |
| Docker experiment accuracy | 62.50% |
| Logical simulation accuracy | 61.50% |
| Three-round Docker experiment accuracy | 69.50% |

## Project Structure

    src/clients/       Edge training and data generation
    src/models/        Neural network architecture
    src/federated/     Federated coordination and aggregation
    src/security/      Homomorphic encryption and key ownership
    src/evaluation/    Global model evaluation
    tests/            Automated unit tests
    scripts/          Validation and scalability experiments
    reports/          Experimental evidence
    .github/          Automated CI workflows

## Project Status

Core Mid-Project Review demonstration: validated.

Hundreds-of-isolated-containers deployment validation
remains outstanding.

Week 3 planned implementation:

- Gradient quantization.
- Gradient sparsification.
- Differential privacy.
- Byzantine fault tolerance.

Week 4 planned implementation:

- Centralized model baseline.
- Performance benchmarking.
- Administrative dashboard.
- Final documentation.

## Security Limitations

This is a research prototype, not a production-certified
cryptographic system.

Process-level isolation does not establish protection
against a compromised host or malicious coordinator.

The in-process scalability experiment does not provide
container or process-level secret-key isolation.

## Documentation

See MIDWEEK_VALIDATION_REPORT.md and the reports directory
for experimental results and outstanding limitations.
