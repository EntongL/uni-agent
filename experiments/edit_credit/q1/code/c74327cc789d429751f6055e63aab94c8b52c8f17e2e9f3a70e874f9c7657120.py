import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(
    x_indices, weight, bias, output,
    embedding_dim,
    BLOCK_E: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    # Load the class index for this batch element
    idx = tl.load(x_indices + batch_idx)
    # output[batch_idx, :] = ReLU(weight[idx, :] + bias)
    # weight shape: (classes, embedding_dim), row idx is the selected class
    e_offsets = tl.arange(0, BLOCK_E)
    w_row = tl.load(weight + idx * embedding_dim + e_offsets)
    b = tl.load(bias + e_offsets)
    result = tl.maximum(w_row + b, 0.0)
    tl.store(output + batch_idx * embedding_dim + e_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Match reference: nn.Linear(classes, embedding_dim)
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(torch.long)
        output = torch.empty((x.shape[0], self.embedding_dim),
                             dtype=torch.float32, device=x.device)
        BLOCK_E = triton.next_power_of_2(self.embedding_dim)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, output,
            self.embedding_dim,
            BLOCK_E=BLOCK_E,
        )
        return output
