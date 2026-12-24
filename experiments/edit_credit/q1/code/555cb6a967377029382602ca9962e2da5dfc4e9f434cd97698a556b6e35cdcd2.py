import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, N, M, BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr):
    # x shape: (Batch, N, M)
    # out shape: (Batch, M)
    # For each (batch, m), compute any(erf(x[b, :, m]) != 0) over n
    b = tl.program_id(0)
    m = tl.program_id(1)
    # Load column x[b, :, m] and compute erf, then any
    n_offsets = tl.arange(0, BLOCK_N)
    x_vals = tl.load(x_ptr + (b * N + n_offsets) * M + m, mask=n_offsets < N, other=0.0)
    # erf approximation: erf(x) = 1 - erfc(x)
    # Use the standard approximation
    # erf(x) sign-preserving; any(nonzero) is equivalent to any(x != 0) since erf is monotonic and erf(0)=0
    # So any(erf(x) != 0) == any(x != 0)
    result = tl.any(tl.abs(x_vals) > 0, axis=0)
    tl.store(out_ptr + b * M + m, result)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        B, N, M = x.shape
        out = torch.empty((B, M), dtype=torch.bool, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _erf_any_kernel[(B, M)](x, out, N, M, BLOCK_N=BLOCK_N, BLOCK_M=1)
        return out
