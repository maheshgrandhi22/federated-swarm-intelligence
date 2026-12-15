import tenseal as ts


class FHEKeyOwner:
    """
    Owns the CKKS secret key and decrypts aggregated ciphertexts.
    """

    def __init__(self):
        self._secret_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )

        self._secret_context.global_scale = 2**40
        self._secret_context.generate_galois_keys()

        public_context = self._secret_context.copy()
        public_context.make_context_public()

        self._public_context_bytes = public_context.serialize(
            save_public_key=True,
            save_secret_key=False,
            save_galois_keys=True,
            save_relin_keys=True
        )

    def export_public_context(self):
        """Return serialized public context without secret-key material."""
        return self._public_context_bytes

    def decrypt_weights(self, encrypted_weights):
        """Decrypt a serialized ciphertext using the secret context."""
        if not isinstance(encrypted_weights, bytes):
            raise TypeError("Encrypted weights must be serialized bytes.")

        encrypted_vector = ts.ckks_vector_from(
            self._secret_context,
            encrypted_weights
        )

        return encrypted_vector.decrypt(
            self._secret_context.secret_key()
        )


class FHEPublicKeyClient:
    """
    Encrypts model updates using a public-only CKKS context.
    """

    def __init__(self, public_context_bytes):
        if not isinstance(public_context_bytes, bytes):
            raise TypeError("Public context must be serialized bytes.")

        self._context = ts.context_from(public_context_bytes)

        if self._context.has_secret_key():
            raise ValueError(
                "Client context must not contain a secret key."
            )

    def encrypt_weights(self, weights):
        encrypted_vector = ts.ckks_vector(self._context, weights)
        return encrypted_vector.serialize()


class FHECiphertextAggregator:
    """
    Adds serialized ciphertexts using a public-only context.

    This component has no secret-key reference and no decryption method.
    """

    def __init__(self, public_context_bytes):
        if not isinstance(public_context_bytes, bytes):
            raise TypeError("Public context must be serialized bytes.")

        self._context = ts.context_from(public_context_bytes)

        if self._context.has_secret_key():
            raise ValueError(
                "Aggregator context must not contain a secret key."
            )

    def aggregate(self, encrypted_updates):
        if not encrypted_updates:
            raise ValueError("No encrypted updates provided.")

        if any(not isinstance(update, bytes) for update in encrypted_updates):
            raise TypeError(
                "Every encrypted update must be serialized bytes."
            )

        aggregated = ts.ckks_vector_from(
            self._context,
            encrypted_updates[0]
        )

        for update in encrypted_updates[1:]:
            encrypted_vector = ts.ckks_vector_from(
                self._context,
                update
            )
            aggregated += encrypted_vector

        return aggregated.serialize()


    def average_weighted(self, encrypted_updates, total_samples):
        if type(total_samples) is not int or total_samples <= 0:
            raise ValueError("Invalid total sample count.")

        encrypted_sum = self.aggregate(encrypted_updates)

        vector = ts.ckks_vector_from(
            self._context,
            encrypted_sum
        )

        average = vector * (1.0 / total_samples)

        return average.serialize()


class FHEEncryption:
    """
    Compatibility facade for the original single-process demonstration.

    New federated aggregation code should use the separate key-owner,
    public-client, and ciphertext-aggregator components directly.
    """

    def __init__(self):
        self.key_owner = FHEKeyOwner()
        public_context = self.key_owner.export_public_context()

        self.client = FHEPublicKeyClient(public_context)
        self.aggregator = FHECiphertextAggregator(public_context)

    def encrypt_weights(self, weights):
        return self.client.encrypt_weights(weights)

    def decrypt_weights(self, encrypted_weights):
        return self.key_owner.decrypt_weights(encrypted_weights)

    def aggregate_encrypted_updates(self, encrypted_updates):
        if not encrypted_updates:
            raise ValueError("No encrypted updates provided.")

        encrypted_sum = self.aggregator.aggregate(encrypted_updates)

        context = ts.context_from(
            self.key_owner.export_public_context()
        )

        encrypted_vector = ts.ckks_vector_from(context, encrypted_sum)
        encrypted_average = encrypted_vector * (
            1.0 / len(encrypted_updates)
        )

        return encrypted_average.serialize()


if __name__ == "__main__":
    fhe = FHEEncryption()

    client_updates = [
        [0.2, 0.4, 0.6],
        [0.4, 0.6, 0.8],
        [0.6, 0.8, 1.0]
    ]

    encrypted_updates = [
        fhe.encrypt_weights(update)
        for update in client_updates
    ]

    encrypted_average = fhe.aggregate_encrypted_updates(
        encrypted_updates
    )

    decrypted_average = fhe.decrypt_weights(encrypted_average)

    expected_average = [
        sum(values) / len(client_updates)
        for values in zip(*client_updates)
    ]

    maximum_difference = max(
        abs(actual - expected)
        for actual, expected in zip(
            decrypted_average, expected_average
        )
    )

    print("SEPARATED-ROLE FHE TEST")
    print("Participating clients:", len(client_updates))
    print("Encrypted updates:", len(encrypted_updates))
    print("Client has secret key:", fhe.client._context.has_secret_key())
    print(
        "Aggregator has secret key:",
        fhe.aggregator._context.has_secret_key()
    )
    print("Decrypted average:", decrypted_average)
    print("Expected average:", expected_average)
    print("Maximum numerical difference:", maximum_difference)
    print("FHE TEST COMPLETED")
