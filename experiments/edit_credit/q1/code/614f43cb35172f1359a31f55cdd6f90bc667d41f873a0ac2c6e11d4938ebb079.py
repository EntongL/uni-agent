import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _std_round_kernel(x_ptr, out_ptr, M, N, dim, unbiased, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if dim == 0:
        # reduce along axis 0, output shape [N]; each program handles one column
        col = pid
        offs = tl.arange(0, BLOCK)
        mask = offs < M
        x = tl.load(x_ptr + offs * N + col, mask=mask, other=0.0)
        mean = tl.sum(x) / M
        diff = x - mean
        var = tl.sum(diff * diff)
        if unbiased:
            var = var / (M - 1)
        else:
            var = var / M
        std = tl.sqrt(var)
        result = tl.floor(std + 0.5)
        tl.store(out_ptr + col, result)
    else:
        # reduce along axis 1, output shape [M]; each program handles one row
        m = pid
        offs = tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + m * N + offs, mask=mask, other=0.0)
        mean = tl.sum(x) / N
        diff = x - mean
        var = tl.sum(diff * diff)
        if unbiased:
            var = var / (N - 1)
        else:
            var = var / N
        std = tl.sqrt(var)
        result = tl.floor(std + 0.5)
        tl.store(out_ptr + m, result)


class ModelNew(nn.Module):
    def __init__(self, dim, unbiased):
        super().__init__()
        self.dim = dim
        self.unbiased = unbiased

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((N,) if self.dim == 0 else (M,), dtype=x.dtype, device=x.device)
        BLOCK = 256
        grid = (N,) if self.dim == 0 else (M,)
        _std_round_kernel[grid](x, out, M, N, self.dim, self.unbiased, BLOCK=BLOCK)
        return out
