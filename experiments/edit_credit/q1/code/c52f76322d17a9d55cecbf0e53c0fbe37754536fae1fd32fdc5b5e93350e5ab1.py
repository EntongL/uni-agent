import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_count_nonzero_kernel(
    X, OUT,
    M, N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Each program handles one row-block of M rows, full N columns.
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    mask_m = offs_m < M
    mask_n = offs_n < N
    mask = mask_m[:, None] & mask_n[None, :]

    x_ptrs = X + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=mask, other=0.0)

    # tanh
    xt = tl.math.tanh(x)

    # count nonzero along N (dim=1)
    nonzero = (xt != 0.0).to(tl.int32)
    cnt = tl.sum(nonzero, axis=1)

    out_ptrs = OUT + offs_m
    tl.store(out_ptrs, cnt, mask=mask_m)


class ModelNew(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    def forward(self, x):
        x = x.contiguous()
        M = x.shape[0]
        N = x.shape[1]
        out = torch.empty((M,), device=x.device, dtype=torch.int64)

        BLOCK_M = 1
        BLOCK_N = triton.next_power_of_2(N)
        grid = (triton.cdiv(M, BLOCK_M),)
        _tanh_count_nonzero_kernel[grid](
            x, out, M, N,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        return out


def get_inputs():
    return [torch.randn(64, 128)]


def get_init_inputs():
    return [1]
