import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(
    X_ptr, VALUES_ptr, OUT_ptr,
    M, N, VALUES_N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_VALUES: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    x_ptrs = X_ptr + offs_m[:, None] * N + offs_n[None, :]
    x = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # Load values (1D tensor)
    offs_v = tl.arange(0, BLOCK_VALUES)
    v_mask = offs_v < VALUES_N
    values = tl.load(VALUES_ptr + offs_v, mask=v_mask, other=float('inf'))

    # Broadcast compare: (BLOCK_M, BLOCK_N, 1) == (1, 1, BLOCK_VALUES) -> (BLOCK_M, BLOCK_N, BLOCK_VALUES)
    match = (silu_x[:, :, None] == values[None, None, :])
    # Reduce: any match along values axis -> (BLOCK_M, BLOCK_N)
    result = tl.any(match, axis=2)

    # Store boolean result
    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        VALUES_N = values.shape[0]

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_VALUES = triton.next_power_of_2(VALUES_N)

        out = torch.empty((M, N), dtype=torch.bool, device=x.device)

        grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
        _silu_isin_kernel[grid](
            x, values, out,
            M, N, VALUES_N,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_VALUES=BLOCK_VALUES,
        )
        return out
