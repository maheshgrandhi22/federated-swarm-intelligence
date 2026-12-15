import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import torch

from src.federated.coordinator import FederatedCoordinator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clients", type=int, default=200)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    if args.clients < 3 or not 1 <= args.workers <= 4:
        raise ValueError("Invalid clients or worker count.")

    torch.manual_seed(42)

    coordinator = FederatedCoordinator(
        num_clients=args.clients,
        aggregation_mode="encrypted",
        execution_backend="docker"
    )

    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    progress_path = reports / (
        f"scale_progress_{args.clients}_{stamp}.jsonl"
    )

    report_path = reports / (
        "midproject_scalability.json"
        if args.clients == 200
        else f"midproject_parallel_{args.clients}.json"
    )

    if report_path.exists():
        raise FileExistsError(report_path)

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    original_worker = coordinator.docker_worker_runner.run_worker

    pending = {}
    completed = 0
    start = time.perf_counter()

    print("Total clients:", args.clients, flush=True)
    print("Parallel worker limit:", args.workers, flush=True)
    print("Progress log:", progress_path, flush=True)

    with progress_path.open("x", encoding="utf-8") as log:
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:

            def parallel_worker(
                client_index,
                global_state,
                epochs=2,
                public_context=None
            ):
                nonlocal completed

                if not pending:
                    end = min(
                        client_index + args.workers,
                        args.clients
                    )

                    for index in range(client_index, end):
                        pending[index] = executor.submit(
                            original_worker,
                            client_index=index,
                            global_state=global_state,
                            epochs=epochs,
                            public_context=public_context
                        )

                response = pending.pop(client_index).result()

                assert isinstance(
                    response["encrypted_update"], bytes
                )

                assert "model_state" not in response
                assert "global_state" not in response

                assert response["client_id"] == (
                    f"edge-{client_index:03d}"
                )

                completed += 1

                record = {
                    "client_id": response["client_id"],
                    "completed": completed,
                    "total_clients": args.clients,
                    "samples": response["samples"],
                    "elapsed_seconds": round(
                        time.perf_counter() - start, 2
                    )
                }

                log.write(json.dumps(record) + "\n")
                log.flush()

                if (
                    completed % 5 == 0
                    or completed == args.clients
                ):
                    print(
                        f"Progress: {completed}/{args.clients} | "
                        f"{completed / args.clients * 100:.1f}% | "
                        f"Elapsed: {record['elapsed_seconds']}s",
                        flush=True
                    )

                return response

            coordinator.docker_worker_runner.run_worker = (
                parallel_worker
            )

            result = coordinator.run_round(1, epochs=1)

    ids = [
        item["client_id"]
        for item in result["client_results"]
    ]

    evaluation = result["evaluation"]

    assert completed == args.clients
    assert result["participating_clients"] == args.clients
    assert result["total_samples"] == args.clients * 100
    assert len(set(ids)) == args.clients
    assert math.isfinite(evaluation["test_loss"])
    assert 0 <= evaluation["accuracy"] <= 1

    summary = {
        "commit": commit,
        "execution_backend": "docker",
        "aggregation_mode": "encrypted",
        "execution_strategy": "bounded_parallel",
        "configured_worker_limit": args.workers,
        "participating_clients": args.clients,
        "unique_clients": len(set(ids)),
        "total_samples": result["total_samples"],
        "accuracy": evaluation["accuracy"],
        "test_loss": evaluation["test_loss"],
        "elapsed_seconds": round(
            time.perf_counter() - start, 2
        ),
        "individual_plaintext_weights_received": False,
        "progress_log": str(progress_path),
        "client_ids": ids
    }

    report_path.write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    print(json.dumps({
        key: value
        for key, value in summary.items()
        if key != "client_ids"
    }, indent=2))

    print("PASS: Encrypted scalability validation completed.")
    print("Evidence saved:", report_path)


if __name__ == "__main__":
    main()
