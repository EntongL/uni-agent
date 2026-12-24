import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _one_hot_linear_relu(x_ptr, w_ptr, b_ptr, out_ptr,
                         N, C,
                         BN: tl.constexpr):
    pid_m = tl.program_id(0)
    idx = tl.load(x_ptr + pid_m)

    for n0 in range(0, N, BN):
        offs_n = n0 + tl.arange(0, BN)
        wrow = tl.load(w_ptr + offs_n * C + idx).to(tl.float32)
        brow = tl.load(b_ptr + offs_n).to(tl.float32)
        val = tl.maximum(wrow + brow, 0.0)
        tl.store(out_ptr + pid_m * N + offs_n, val)


class ModelNew(nn.Module):
    def __init__(self, classes, embedding_dim):
        super().__init__()
        self.classes = classes
        self.embedding_dim = embedding_dim
        self.register_buffer("W", torch.empty((embedding_dim, classes), dtype=torch.float32))
        self.register_buffer("b", torch.empty((embedding_dim,), dtype=torch.float32))

    def forward(self, x):
        x = x.contiguous()
        M = x.numel()
        N = self.embedding_dim
        C = self.classes
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)

        BN = 128
        grid = (M,)
        _one_hot_linear_relu[grid](x, self.W, self.b, out, N, C,
                                   BN=BN)
        return out.view(x.shape[0], N)
