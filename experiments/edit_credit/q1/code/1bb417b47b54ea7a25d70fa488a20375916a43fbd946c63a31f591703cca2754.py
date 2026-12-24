import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr,
                                C, D,
                                BLOCK_D: tl.constexpr):
    # one-hot row selects exactly one class e; y[c] = W[c, e] + b[c]
    row = tl.program_id(0)
    e = tl.load(x_ptr + row)
    c = tl.arange(0, BLOCK_D)
    mask = c < C
    w = tl.load(w_ptr + c * D + e, mask=mask)
    b = tl.load(b_ptr + c, mask=mask)
    y = tl.maximum(w + b, 0.0)
    tl.store(out_ptr + row * C + c, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = int(classes)
        self.embedding_dim = int(embedding_dim)
        # Mirror nn.Linear(classes -> embedding_dim): weight (out, in) = (C, D), bias (C,)
        self.weight = nn.Parameter(torch.empty(self.classes, self.embedding_dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(self.classes, dtype=torch.float32))

    def forward(self, x):
        x = x.reshape(-1)
        B = x.numel()
        C = self.classes
        D = self.embedding_dim
        out = torch.empty((B, C), dtype=torch.float32, device=x.device)
        BLOCK_D = 64
        grid = (B,)
        _one_hot_linear_relu_kernel[grid](x, self.weight, self.bias, out, C, D, BLOCK_D=BLOCK_D)
        return out
