import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_mean_kernel(x_ptr, out_ptr, N, S, dim,
                         BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr):
    # x: shape (N, S).  softmax(x, dim) then mean(x, dim) -> out shape (N, S).
    #   dim == 1 : reduce over S (contiguous) ; out[n, 0] = mean_s softmax_s(x[n, s])
    #   dim == 0 : reduce over N (strided)    ; out[0, s] = mean_n softmax_n(x[n, s])
    n = tl.program_id(0)
    s = tl.program_id(1)

    if dim == 1:
        offs_s = tl.arange(0, BLOCK_S)
        mask_s = offs_s < S
        x = tl.load(x_ptr + n * S + offs_s, mask=mask_s, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        val = tl.sum(e, axis=0) / S
        tl.store(out_ptr + n * S, val)
    else:
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        x = tl.load(x_ptr + offs_n * S + s, mask=mask_n, other=float('-inf'))
        x_max = tl.max(x, axis=0)
        e = tl.exp(x - x_max)
        val = tl.sum(e, axis=0) / N
        tl.store(out_ptr + s, val)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        shape = list(x.shape)
        ndim = len(shape)
        d = self.dim % ndim

        if ndim == 2:
            N, S = shape
            out = torch.empty((N, S), device=x.device, dtype=x.dtype)
            BLOCK_N = triton.next_power_of_2(N)
            BLOCK_S = triton.next_power_of_2(S)
            if d == 1:
                _softmax_mean_kernel[(N, 1)](x, out, N, S, d, BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S)
            else:
                _softmax_mean_kernel[(1, S)](x, out, N, S, d, BLOCK_N=BLOCK_N, BLOCK_S=BLOCK_S)
            return out

        # General fallback for non-2D shapes: per-row over the reduced dim.
        # out has shape x.shape (reduction axis kept as size 1), matching the reference.
        out = torch.empty_like(x)
        for n in range(shape[0]):
            sub = x[n]                      # shape shape[1:]
            ss = torch.softmax(sub, dim=d - 1)
            m = torch.mean(ss, dim=d - 1)   # shape shape[1:][:-1]
            out[n].copy_(m)
        return out
