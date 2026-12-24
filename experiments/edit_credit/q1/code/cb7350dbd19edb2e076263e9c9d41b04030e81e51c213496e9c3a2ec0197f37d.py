import torch
import triton
import triton.language as tl
import torch.nn as nn


@triton.jit
def _silu_isin_kernel(X_ptr, VALUES_ptr, OUT_ptr,
                      M, N, KV,
                      BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_KV: tl.constexpr):
    pid_m = tl.program_id(0)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)

    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    x = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :], mask=x_mask, other=0.0)

    # SiLU: x * sigmoid(x) = x / (1 + exp(-x))
    silu_x = x / (1.0 + tl.exp(-x))

    # Load all values and check membership via 3D broadcast + reduce max
    offs_kv = tl.arange(0, BLOCK_KV)
    kv_mask = offs_kv < KV
    values = tl.load(VALUES_ptr + offs_kv, mask=kv_mask, other=0.0)

    # match shape: (BLOCK_M, BLOCK_N, BLOCK_KV)
    match = (silu_x[:, :, None] == values[None, None, :]).to(tl.int32)
    # reduce over KV axis: any match => 1
    isin_result = tl.max(match, axis=2)

    out_ptrs = OUT_ptr + offs_m[:, None] * N + offs_n[None, :]
    tl.store(out_ptrs, isin_result, mask=x_mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape, values_shape):
        super().__init__()
        self.silu = nn.SiLU()
        self.values = nn.Parameter(torch.randn(values_shape))

    def forward(self, x, values):
        M, N = x.shape
        KV = values.shape[0]
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_M = 16
        BLOCK_N = triton.next_power_of_2(N)
        BLOCK_KV = triton.next_power_of_2(KV)

        grid = (triton.cdiv(M, BLOCK_M),)
        _silu_isin_kernel[grid](
            x, values, out,
            M, N, KV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_KV=BLOCK_KV,
        )
        return out
