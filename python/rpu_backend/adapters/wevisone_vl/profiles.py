"""Checkpoint and pixel decoder identities for the static R1 programs."""

# hidden size -> model, revision, mask_decoder.pt SHA-256
CHECKPOINTS = {
    2048: ("tencent/WeVisOne-VL-2B", "fcf8c8ca7fa481b514005ef591c8b72bed39618a",
           "5d42d641f5c493e1d3f48869d36f9d74ac2ba2fbd5146db8de513f19084a469f"),
    2560: ("tencent/WeVisOne-VL-4B", "6b44a45873b4bbc7dca383922504430dc60eca23",
           "8528460481bd09d0780c53559b08194c7abbd29dff0d51783b619158acbe7b46"),
}


def decoder_width(sidecar):
    import hashlib

    digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    for width, (_, _, expected) in CHECKPOINTS.items():
        if digest == expected:
            return width
    raise ValueError("Unknown pixel decoder checkpoint")
