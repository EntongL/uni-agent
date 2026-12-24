import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # x shape: [B, N, K, M] flattened as [B, N, K*M]
    # flip along dim 1 (N)
    # out[b, n, k, m] = softplus(x[b, N-1-n, k, m])
    # Grid: B * N programs, each handles K*M elements
    pid = tl.program_id(0)
    b = pid // N
    n = pid % N
    in_idx = N - 1 - n
    # total elements per (b, n) slice = K*M
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x_vals = tl.load(x_ptr + (b * N + in_idx) * M + offs, mask=mask, other=0.0)
    result = tl.log(1.0 + tl.exp(x_vals))
    tl.store(out_ptr + (b * N + n) * M + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        shape = x.shape
        # shape is [B, N, K, M] for 4D, or [B, N, M] for 3D
        if x.ndim == 4:
            B, N, K, M = shape
            # reshape to [B, N, K*M] for processing
            x_2d = x.reshape(B, N, K * M)
            out_2d = torch.empty_like(x_2d)
            BLOCK = triton.next_power_of_2(K * M)
            grid = (B * N,)
            _softplus_flip_kernel[grid](x_2d, out_2d, N, K * M, BLOCK=BLOCK)
            return out_2d.reshape(shape)
        else:
            B, N, M = shape
            out = torch.empty_like(x)
            BLOCK = triton.next_power_of_2(M)
            grid = (B * N,)
            _softplus_flip_kernel[grid](x, out, N, M, BLOCK=BLOCK)
            return out
