import base64
import json
import math
import subprocess

from src.optimization.gradient_optimizer import validate_compression

from src.federated.model_protocol import (
    encode_state_dict,
    decode_state_dict
)


class DockerWorkerRunner:
    """
    Executes isolated Docker edge workers and exchanges model states
    through standard input and standard output.
    """

    def __init__(
        self,
        compose_file="compose.yaml",
        timeout=600,
        quantization_bits=None,
        keep_ratio=1.0
    ):
        validate_compression(
            quantization_bits, keep_ratio
        )

        self.quantization_bits = quantization_bits
        self.keep_ratio = keep_ratio

        self.compose_file = compose_file
        self.timeout = timeout

    def run_worker(self, client_index, global_state, epochs=2, public_context=None):
        if isinstance(client_index, bool) or not isinstance(client_index, int):
            raise ValueError("Client index must be an integer.")

        if client_index < 0:
            raise ValueError(
                "Client index must be non-negative."
            )

        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("Epochs must be a positive integer.")

        client_id = f"edge-{client_index:03d}"
        service_name = f"edge-client-{(client_index % 3) + 1}"

        request = {
            "protocol_version": 1,
            "epochs": epochs,
            "global_state": encode_state_dict(global_state)
        }

        if public_context is not None:
            if not isinstance(public_context, bytes) or not public_context:
                raise ValueError("Invalid public encryption context.")

            request["aggregation_mode"] = "encrypted"
            request["public_context"] = base64.b64encode(
                public_context
            ).decode("ascii")

        if (
            self.quantization_bits is not None
            or self.keep_ratio < 1.0
        ):
            request["quantization_bits"] = self.quantization_bits
            request["keep_ratio"] = self.keep_ratio

        command = [
            "docker", "compose",
            "-f", self.compose_file,
            "run", "--rm", "-T", "--no-deps",
            "-e", f"CLIENT_ID={client_index}",
            "-e", f"LOCAL_EPOCHS={epochs}",
            service_name,
            "python", "-m", "src.clients.docker_worker"
        ]

        try:
            completed = subprocess.run(
                command,
                input=json.dumps(request),
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"Docker worker {client_id} timed out."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "Could not execute Docker Compose."
            ) from exc

        if completed.returncode != 0:
            raise RuntimeError(
                f"Docker worker {client_id} failed: "
                f"{completed.stderr.strip()}"
            )

        try:
            response = json.loads(completed.stdout)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(
                f"Docker worker {client_id} returned invalid JSON."
            ) from exc

        if not isinstance(response, dict):
            raise ValueError("Worker response must be a JSON object.")

        if response.get("protocol_version") != 1:
            raise ValueError("Unsupported worker response protocol.")

        if response.get("client_id") != client_id:
            raise ValueError("Worker returned an unexpected client ID.")

        samples = response.get("samples")
        if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
            raise ValueError("Worker returned an invalid sample count.")

        if public_context is not None:
            expected_fields = {
                "protocol_version",
                "client_id",
                "samples",
                "epochs",
                "encrypted_update"
            }

            if set(response) != expected_fields:
                raise ValueError("Unexpected encrypted worker fields.")

            if type(response.get("epochs")) is not int or response["epochs"] != epochs:
                raise ValueError("Invalid encrypted worker epoch count.")

            encoded = response["encrypted_update"]

            if not isinstance(encoded, str):
                raise ValueError("Invalid ciphertext encoding.")

            ciphertext = base64.b64decode(encoded, validate=True)

            if not ciphertext:
                raise ValueError("Empty encrypted update.")

            return {
                "client_id": client_id,
                "samples": samples,
                "epochs": epochs,
                "encrypted_update": ciphertext
            }

        average_loss = response.get("average_loss")
        if (
            isinstance(average_loss, bool)
            or not isinstance(average_loss, (int, float))
            or not math.isfinite(average_loss)
        ):
            raise ValueError("Worker returned an invalid training loss.")

        if response.get("epochs") != epochs:
            raise ValueError("Worker returned an unexpected epoch count.")

        class_0 = response.get("class_0")
        class_1 = response.get("class_1")

        for label, count in (("class_0", class_0), ("class_1", class_1)):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"Worker returned an invalid {label} count.")

        if class_0 + class_1 != samples:
            raise ValueError("Worker class counts do not match its sample count.")

        updated_state = decode_state_dict(
            response.get("global_state"),
            global_state
        )

        return {
            "client_id": client_id,
            "samples": samples,
            "average_loss": float(average_loss),
            "epochs": epochs,
            "class_0": class_0,
            "class_1": class_1,
            "model_state": updated_state
        }
