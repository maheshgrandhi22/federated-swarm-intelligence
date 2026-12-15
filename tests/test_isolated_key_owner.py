import os
import unittest

from src.security.isolated_key_owner import (
    ProcessIsolatedKeyOwner
)

from src.security.fhe_encryption import (
    FHEPublicKeyClient,
    FHECiphertextAggregator
)


class TestIsolatedKeyOwner(unittest.TestCase):

    def test_separate_process_encrypted_aggregation(self):
        with ProcessIsolatedKeyOwner() as owner:
            self.assertNotEqual(owner.pid, os.getpid())

            public_context = owner.export_public_context()

            client = FHEPublicKeyClient(public_context)
            aggregator = FHECiphertextAggregator(public_context)

            self.assertFalse(client._context.has_secret_key())
            self.assertFalse(aggregator._context.has_secret_key())

            encrypted_updates = [
                client.encrypt_weights([2.0, 4.0]),
                client.encrypt_weights([4.0, 8.0])
            ]

            encrypted_average = aggregator.average_weighted(
                encrypted_updates,
                2
            )

            result = owner.decrypt_weights(encrypted_average)

            self.assertAlmostEqual(result[0], 3.0, places=5)
            self.assertAlmostEqual(result[1], 6.0, places=5)

            with self.assertRaises(RuntimeError):
                owner.decrypt_weights(encrypted_average)

        self.assertIsNotNone(owner.process.poll())


if __name__ == "__main__":
    unittest.main()
