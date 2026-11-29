"""Paddle-to-PyTorch state-dict naming rules."""


def map_paddle_key(key):
    if key.endswith("._mean"):
        return key[: -len("._mean")] + ".running_mean"
    if key.endswith("._variance"):
        return key[: -len("._variance")] + ".running_var"
    return key


def canonical_torch_key(key):
    if key.endswith(".num_batches_tracked"):
        return None
    return key


def map_vgg_key(key):
    index_text, suffix = key.split(".", 1)
    index = int(index_text)
    ranges = [
        (0, 4, "enc_1"),
        (4, 11, "enc_2"),
        (11, 18, "enc_3"),
        (18, 31, "enc_4"),
        (31, 44, "enc_5"),
    ]
    for start, stop, prefix in ranges:
        if start <= index < stop:
            return f"{prefix}.{index - start}.{suffix}"
    return None
