import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                D,
                                BLOCK_D: tl.constexpr):
    # one-hot(x) @ W^T + b then ReLU.  x selects exactly one class column c of W.
    # W is stored (D, C) row-major (== nn.Linear weight (out,in) contiguous); the one-hot
    # collapses the matmul to a single column read: y[d] = W[d, c] + b[d].
    row = tl.program_id(0)
    c = tl.load(x_ptr + row)
    d = tl.arange(0, BLOCK_D)
    md = d < D
    wcol = tl.load(w_ptr + d * D + c, mask=md, other=0.0)      # W[d, c]
    bcol = tl.load(b_ptr + d, mask=md, other=0.0)              # b[d]
    y = tl.maximum(wcol + bcol, 0.0)
    tl.store(out_ptr + row * D + d, y, mask=md)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        # float32 params; weight shape (embedding_dim, classes) == nn.Linear(out,in) contiguous.
        self.weight = nn.Parameter(torch.empty(self.embedding_dim, self.classes, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.reshape(-1)
        B = x.numel()
        D = self.embedding_dim
        out = torch.empty((B, D), dtype=torch.float32, device=x.device)
        BLOCK_D = 1024
        grid = (B,)
        _one_hot_linear_relu_kernel[grid](x, self.weight, self.bias, out, D, BLOCK_D=BLOCK_D)
        return out
