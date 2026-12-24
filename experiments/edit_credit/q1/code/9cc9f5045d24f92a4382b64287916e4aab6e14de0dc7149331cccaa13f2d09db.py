import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, weight_ptr, bias_ptr, out_ptr,
                                 batch_size, classes, embedding_dim,
                                 BLOCK_EMBED: tl.constexpr):
    pid = tl.program_id(0)
    # Each program handles one batch element
    idx = tl.load(x_ptr + pid)
    # Load the column of weight corresponding to this class index
    # weight shape: (embedding_dim, classes), we want weight[:, idx]
    embed_offsets = tl.arange(0, BLOCK_EMBED)
    w = tl.load(weight_ptr + embed_offsets * classes + idx)
    b = tl.load(bias_ptr + embed_offsets)
    result = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + pid * embedding_dim + embed_offsets, result)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        # Match reference: nn.Linear(classes, embedding_dim)
        self.linear = nn.Linear(classes, embedding_dim)

    def forward(self, x):
        x = x.to(torch.int32)
        out = torch.empty((x.shape[0], self.embedding_dim), dtype=torch.float32, device=x.device)
        BLOCK_EMBED = triton.next_power_of_2(self.embedding_dim)
        _one_hot_linear_relu_kernel[(x.shape[0],)](
            x, self.linear.weight, self.linear.bias, out,
            x.shape[0], self.classes, self.embedding_dim,
            BLOCK_EMBED=BLOCK_EMBED,
        )
        return out
