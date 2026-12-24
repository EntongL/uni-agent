import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_tanh_kernel(
    x_ptr,
    out_ptr,
    M,      # number of rows
    NPROG,
    N: tl.constexpr,    # size of reduction dim (dim=1)
    RCHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    for p in range(pid, M, NPROG):
        base = p * N
        best_val = -float("inf")
        best_idx = 0
        for i in tl.static_range(0, N, RCHUNK):
            v = tl.load(x_ptr + base + i + tl.arange(0, RCHUNK))
            block_max = tl.max(v, axis=0)
            if block_max > best_val:
                best_val = block_max
                eq = (v == best_val)
                best_idx = tl.min(tl.where(eq, i + tl.arange(0, RCHUNK), N), axis=0)
        result = tl.math.tanh(best_idx.to(tl.float32))
        tl.store(out_ptr + p, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        shape = list(x.shape)
        N = shape[1]
        M = x.numel() // N
        x2 = x.reshape(M, N).contiguous()
        out = torch.empty((M,), dtype=x2.dtype, device=x2.device)
        NPROG = 256
        _argmax_tanh_kernel[(NPROG,)](
            x2,
            out,
            M,
            NPROG,
            N=N,
            RCHUNK=64,
            num_warps=4,
        )
        return out.reshape(shape[0], *shape[2:])
