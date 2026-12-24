import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_count_nonzero_kernel(
    X, OUT,
    M, N,
    M_TILE: tl.constexpr,
    N_TILE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * M_TILE + tl.arange(0, M_TILE)
    offs_n = pid_n * N_TILE + tl.arange(0, N_TILE)
    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]

    x = tl.load(x_ptrs)

    # row-parallel online softmax across the M axis for this column tile
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    denom = tl.sum(e, axis=0)
    sm = e / denom
    nz = tl.sum((sm > 0).to(tl.int32), axis=0).to(tl.int64)

    out_ptrs = OUT + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, nz[None, :])


class ModelNew(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size

    def forward(self, x):
        x = x.contiguous()
        M, N = x.shape
        M_TILE = min(32, M)
        N_TILE = min(64, N)
        out = torch.empty((M, N), device=x.device, dtype=torch.int64)
        grid = (M // M_TILE, N // N_TILE)
        _softmax_count_nonzero_kernel[grid](
            x, out, M, N, M_TILE=M_TILE, N_TILE=N_TILE,
        )
        # count_nonzero along self.output_size -> sum over that axis
        return out.sum(dim=self.output_size)


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [0, 1]
