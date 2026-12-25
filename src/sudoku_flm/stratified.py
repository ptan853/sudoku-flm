"""Independent Latin hypercube columns for the 81 answer digits."""
import torch
from .token_time import digits


def stratified_times(ids):
    batch, length = ids.shape
    if length != 180 or batch < 1:
        raise ValueError("Expected a nonempty batch of 180-token sequences")
    # Each column assigns every stratum exactly once. Use independent jitter.
    device = ids.device
    ranks = torch.rand((81, batch), device=device, dtype=torch.float64).argsort(dim=1)
    jitter = torch.rand((81, batch), device=device)
    low = ranks.float() / batch
    high = (ranks + 1).float() / batch
    times = torch.minimum((ranks + jitter) / batch, torch.nextafter(high, low))
    result = torch.ones(ids.shape, device=device)
    result[:, digits(device)] = times.T
    return result
