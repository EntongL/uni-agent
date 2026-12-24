import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_4d_kernel(x_ptr, out_ptr, N, K, M, BLOCK_KM: tl.constexpr):
    # x shape: [B, N, K, M]
    # flip along dim 1 (N)
    # out[b, n, k, m] = softplus(x[b, N-1-n, k, m])
    # Grid: B * N programs, each handles K*M elements
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N
    in_idx = N - 1 - n
    # Each program processes K*M elements for this (b, n) pair
    # Flatten K*M into blocks of BLOCK_KM
    km = K * M
    for offset in range(0, km, BLOCK_KM):
        offs = offset + tl.arange(0, BLOCK_KM)
        mask = offs < km
        x_vals = tl.load(x_ptr + (b * N + in_idx) * km + offs, mask=mask, other=0.0)
        result = tl.log(1.0 + tl.exp(x_vals))
        tl.store(out_ptr + (b * N + n) * km + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, K, M = x.shape
        out = torch.empty_like(x)
        km = K * M
        BLOCK_KM = triton.next_power_of_2(km)
        grid = (B * N,)
        _softplus_flip_4d_kernel[grid](x, out, N, K, M, BLOCK_KM=BLOCK_KM)
        return out
