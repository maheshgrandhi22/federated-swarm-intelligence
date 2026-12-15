import base64
import json
import os
import queue
import subprocess
import sys
import threading


class ProcessIsolatedKeyOwner:
    def __init__(self, timeout=120):
        self.timeout = timeout
        self.process = None
        self._public_context = None
        self._used = False
        self._worker_pid = None

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("Key owner cannot be reused.")

        self.process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "src.security.isolated_key_owner"
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8"
        )

        messages = queue.Queue(maxsize=1)

        def receive():
            try:
                messages.put(self.process.stdout.readline())
            except Exception as exc:
                messages.put(exc)

        reader = threading.Thread(
            target=receive,
            daemon=True
        )
        reader.start()

        try:
            line = messages.get(timeout=self.timeout)
            reader.join()

            if isinstance(line, Exception):
                raise line

            message = json.loads(line)

            worker_pid = message.get("pid")
            parent_pid = message.get("parent_pid")
            launcher_pid = self.process.pid

            if (
                type(worker_pid) is not int
                or worker_pid <= 0
                or worker_pid == os.getpid()
            ):
                raise RuntimeError("Invalid key-owner process ID.")

            direct_child = worker_pid == launcher_pid

            windows_redirector = (
                os.name == "nt"
                and parent_pid == launcher_pid
            )

            if not (direct_child or windows_redirector):
                raise RuntimeError(
                    f"Unexpected key owner: worker={worker_pid}, "
                    f"parent={parent_pid}, launcher={launcher_pid}"
                )

            self._worker_pid = worker_pid

            self._public_context = base64.b64decode(
                message["public_context"],
                validate=True
            )

            if not self._public_context:
                raise RuntimeError("Missing public context.")

            return self

        except BaseException:
            self.__exit__(None, None, None)
            reader.join(timeout=5)
            raise

    @property
    def pid(self):
        return self._worker_pid

    def export_public_context(self):
        if self._public_context is None:
            raise RuntimeError("Key owner is not active.")

        return self._public_context

    def decrypt_weights(self, encrypted_weights):
        if self._used:
            raise RuntimeError("Decryption already performed.")

        if not isinstance(encrypted_weights, bytes):
            raise TypeError("Ciphertext must be bytes.")

        if self.process is None or self.process.poll() is not None:
            raise RuntimeError("Key owner is not active.")

        self._used = True

        request = json.dumps({
            "ciphertext": base64.b64encode(
                encrypted_weights
            ).decode("ascii")
        }) + chr(10)

        try:
            output, _ = self.process.communicate(
                input=request,
                timeout=self.timeout
            )

        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise RuntimeError("Key-owner decryption timed out.")

        if self.process.returncode != 0:
            raise RuntimeError("Key-owner process failed.")

        return json.loads(output)["weights"]

    def __exit__(self, exc_type, exc, traceback):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()

            self.process.wait()

            for stream in (self.process.stdin, self.process.stdout):
                if stream is not None:
                    stream.close()

        self._public_context = None


def main():
    from src.security.fhe_encryption import FHEKeyOwner

    key_owner = FHEKeyOwner()

    print(json.dumps({
        "pid": os.getpid(),
        "parent_pid": os.getppid(),
        "public_context": base64.b64encode(
            key_owner.export_public_context()
        ).decode("ascii")
    }), flush=True)

    request = json.loads(sys.stdin.readline())

    ciphertext = base64.b64decode(
        request["ciphertext"],
        validate=True
    )

    weights = key_owner.decrypt_weights(ciphertext)

    print(json.dumps({
        "weights": weights
    }, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
