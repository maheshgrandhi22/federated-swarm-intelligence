import tenseal as ts


class FHEEncryption:
    def __init__(self):
        self.secret_context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,
            coeff_mod_bit_sizes=[60, 40, 40, 60]
        )

        self.secret_context.global_scale = 2**40
        self.secret_context.generate_galois_keys()

        self.public_context = self.secret_context.copy()
        self.public_context.make_context_public()

    def encrypt_weights(self, weights):
        return ts.ckks_vector(self.public_context, weights)

    def decrypt_weights(self, encrypted_weights):
        return encrypted_weights.decrypt(
            self.secret_context.secret_key()
        )

    @staticmethod
    def aggregate_encrypted_updates(encrypted_updates):
        if not encrypted_updates:
            raise ValueError("No encrypted updates provided.")

        aggregated = encrypted_updates[0]

        for update in encrypted_updates[1:]:
            aggregated += update

        return aggregated * (1.0 / len(encrypted_updates))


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

    print("ENCRYPTED FEDERATED AGGREGATION TEST")
    print("Participating clients:", len(client_updates))
    print("Encrypted updates:", len(encrypted_updates))
    print(
        "Public context has secret key:",
        fhe.public_context.has_secret_key()
    )
    print("Decrypted average:", decrypted_average)
    print("Expected average:", expected_average)
    print("Maximum numerical difference:", maximum_difference)
    print("ENCRYPTED AGGREGATION TEST COMPLETED")
