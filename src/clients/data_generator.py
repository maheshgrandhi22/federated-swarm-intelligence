import torch


def generate_non_iid_data(num_samples=100, input_size=10, client_id=0):
    """
    Generate synthetic client-specific data with different class distributions.
    """

    generator = torch.Generator().manual_seed(100 + client_id)

    if client_id % 3 == 0:
        labels = torch.zeros(num_samples, dtype=torch.long)
    elif client_id % 3 == 1:
        labels = torch.ones(num_samples, dtype=torch.long)
    else:
        labels = torch.randint(0, 2, (num_samples,), generator=generator)

    features = torch.randn(
        num_samples, input_size, generator=generator
    )

    features += labels.unsqueeze(1).float() * 1.5

    return features, labels


if __name__ == "__main__":
    for client_id in range(3):
        features, labels = generate_non_iid_data(
            num_samples=100,
            client_id=client_id
        )

        print(
            f"Client {client_id + 1}: "
            f"class 0 = {(labels == 0).sum().item()}, "
            f"class 1 = {(labels == 1).sum().item()}"
        )
