# Privacy-Preserving Federated Swarm Intelligence
## Mid-Project Validation Report

Date: 15 December 2026

## 1. Project Objective

Develop a privacy-preserving federated learning framework
using isolated edge devices, non-IID datasets, neural networks,
Federated Averaging and CKKS homomorphic encryption.

## 2. Week 1 Implementation

- Docker Compose edge-device infrastructure implemented.
- Synthetic non-IID client datasets implemented.
- PyTorch neural network and local training implemented.
- Baseline sample-weighted FedAvg validated.
- Dynamic edge-client identification implemented.
- Ten isolated Docker clients successfully validated.
- 200 logical clients successfully simulated.

## 3. Week 2 Implementation

- TenSEAL CKKS encryption implemented.
- Client-side encryption integrated into Docker workers.
- Weighted model aggregation performed on ciphertexts.
- Public-only encryption and aggregation contexts verified.
- Secret-key ownership separated into another Python process
  for encrypted Docker execution.
- GitHub Actions automated validation workflow implemented.

## 4. Validation Results

- Unit tests: 35/35 passed.
- Unit test duration: 15.192 seconds.
- Python compilation: passed.
- Docker Compose configuration: passed.
- Git diff validation: passed.
- Earlier encrypted FedAvg numerical error: approximately 1.49e-08.
- Separate-process CKKS averaging error: below 1e-05.

## 5. Docker Scalability Experiment

- Participating clients: 10.
- Unique clients: 10.
- Training samples: 1000.
- Aggregation mode: encrypted.
- Concurrent worker limit: 1.
- Global accuracy: 62.50%.
- Test loss: 0.653279185295105.
- Execution duration: 217.30 seconds.
- Individual plaintext model weights received: No.
- Result: PASS.

Evidence:
reports/midproject_parallel_10.json

## 6. Large-Scale Logical Simulation

- Participating clients: 200.
- Unique clients: 200.
- Training samples: 20000.
- Aggregation mode: encrypted.
- Execution backend: in_process.
- Global accuracy: 61.50%.
- Test loss: 0.651893138885498.
- Execution duration: 18.23 seconds.
- Result: PASS.

This experiment does not provide Docker isolation or
process-level secret-key isolation.

Evidence:
reports/midproject_simulation_200.json

## 7. Multi-Round Encrypted Docker Training

Five clients participated in three federated rounds.
Each client trained for two local epochs per round.

| Round | Accuracy | Test Loss | Duration |
| --- | --- | --- | --- |
| 1 | 62.50% | 0.638768 | 57.42 s |
| 2 | 65.50% | 0.612936 | 66.43 s |
| 3 | 69.50% | 0.586306 | 56.37 s |

Accuracy improved by 7 percentage points.
Test loss decreased by approximately 8.21%.

Evidence:
reports/midproject_multiround.json

## 8. Security Architecture

The Docker execution mode encrypts individual model weights
inside edge containers before transmission.

The aggregation context contains no secret key.
The key owner generates its secret key in a separate process
and decrypts the final aggregate.

Raw training records are not transmitted by the implemented
worker protocol.

Process isolation is not protection against a compromised
host or malicious coordinator.

## 9. Development Environment

- Python: 3.12.10
- PyTorch: 2.15.0
- TenSEAL: 0.3.18
- NumPy: 2.5.5
- Docker and Docker Compose
- Git and GitHub Actions

## 10. Development Commits

0605d8f - Client-side FHE encryption with isolated Docker workers.

05cdef6 - Separate FHE secret-key ownership process.

631521e - Scalable isolated Docker edge-client simulation.

## 11. Limitations and Outstanding Work

- The sequential 200-client Docker experiment was interrupted
  after at least 90 completed worker responses.
- The parallel 200-client Docker experiment failed because
  worker edge-078 exceeded its execution timeout.
- Full 200-client isolated Docker aggregation remains unvalidated.
- Docker memory allocation was approximately 3.5 GiB.
- Formal cryptographic peer review remains unverified.
- Latest GitHub Actions results require confirmation.
- Historical daily commit coverage is incomplete.
- Differential privacy and Byzantine fault tolerance are pending.
- Formal zero-knowledge privacy has not been established.

## 12. Mid-Project Conclusion

The three core mid-project review criteria have been
demonstrated at the validated experimental scale.

The system supports federated learning, non-IID local data,
encrypted model aggregation, isolated Docker training and
separate secret-key ownership in Docker mode.

Full deployment-scale validation remains outstanding.

## 13. Next Development Phase

Week 3:
- Gradient quantization.
- Gradient sparsification.
- Differential privacy.
- Byzantine fault-tolerant aggregation.
- Malicious node detection.

Week 4:
- Centralized training baseline.
- Communication and convergence benchmarking.
- Administrative dashboard.
- Final security and benchmark report.
