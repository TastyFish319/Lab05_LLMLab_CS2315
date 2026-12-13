import torch
import numpy as np

def get_batch(
    dataset: np.array,
    batch_size: int,
    context_length: int,
    device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    # 1. Randomly sample starting positions
    starts = np.random.randint(
        0,
        len(dataset) - context_length,
        size=batch_size
    )

    # 2. Construct indices sequences
    offsets = np.arange(context_length + 1)
    indices = starts[:, None] + offsets[None, :]

    sequences = dataset[indices]     # reduce memory visits

    # 3. Generate inputs and outputs
    inputs = sequences[:, :-1]
    targets = sequences[:, 1:]

    # 4. Convert to tensors
    inputs = torch.as_tensor(
        inputs,
        dtype=torch.long,
        device=device
    )
    targets = torch.as_tensor(
        targets,
        dtype=torch.long,
        device=device
    )

    return inputs, targets