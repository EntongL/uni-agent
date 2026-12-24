import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softplus_flip_kernel(x_ptr, out_ptr, N, M, BLOCK: tl.constexpr):
    # x shape: [B, N, M]; flip along dim 1 (N)
    # out[b, n, m] = softplus(x[b, N-1-n, m])
    pid = tl.program_id(0)
    # each program handles one (b, m) column? Instead tile over flattened output.
    # Total elements = B*N*M. We tile over the flattened output index.
    # But we need to map output index back to input index with flip on dim 1.
    # Let's use a 2D approach: grid over (b, n) pairs, each handling M elements.
    # Actually simpler: grid over b and n, each program loads x[b, N-1-n, :] and writes out[b, n, :]
    b = pid // N
    n = pid % N
    # load x[b, N-1-n, 0:M]
    in_idx = N - 1 - n
    offs = tl.arange(0, BLOCK)
    mask = offs < M
    x_vals = tl.load(x_ptr + (b * N + in_idx) * M + offs, mask=mask, other=0.0)
    # softplus: log(1 + exp(x)), use stable form
    result = tl.log(1.0 + tl.exp(x_vals))
    tl.store(out_ptr + (b * N + n) * M + offs, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, M = x.shape
        out = torch.empty_like(x)
        BLOCK = triton.next_power_of_2(M)
        grid = (B * N,)
        _softplus_flip_kernel[grid](x, out, N, M, BLOCK=BLOCK)
        return out
