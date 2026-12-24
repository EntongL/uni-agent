import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                D,
                                BLOCK_D: tl.constexpr):
    # one-hot row selects exactly one class c; y[e] = W[e, c] + b[e]
    row = tl.program_id(0)
    c = tl.load(x_ptr + row)
    e = tl.arange(0, BLOCK_D)
    mask = e < D
    w = tl.load(w_ptr + e * D + c, mask=mask)
    b = tl.load(b_ptr + e, mask=mask)
    y = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + row * D + e, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        self.weight = nn.Parameter(torch.empty(self.embedding_dim, self.classes, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(self.embedding_dim, dtype=torch.float32))

    def forward(self, x):
        x = x.reshape(-1)
        B = x.numel()
        D = self.embedding_dim
        out = torch.empty((B, D), dtype=torch.float32, device=x.device)
        BLOCK_D = 64
        grid = (B,)
        _one_hot_linear_relu_kernel[grid](x, self.weight, self.bias, out, D, BLOCK_D=BLOCK_D)
        return out
