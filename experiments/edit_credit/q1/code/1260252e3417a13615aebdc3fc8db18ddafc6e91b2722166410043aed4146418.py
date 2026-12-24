import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _erf_any_kernel(x_ptr, out_ptr, N, M, K, BLOCK_SIZE: tl.constexpr):
    """Compute torch.any(torch.erf(x), dim=1) for x of shape (N, M, K).
    Since erf(x)==0 iff x==0, this is equivalent to checking if any x[n,m,k] != 0.
    Each program handles one (n, k) output position, looping over m dimension."""
    n = tl.program_id(0)
    k = tl.program_id(1)

    # We need to check if any x[n, m, k] is nonzero for m in [0, M)
    # x is contiguous with shape (N, M, K), stride (M*K, K, 1)
    any_nonzero = tl.zeros((), dtype=tl.int32)

    for m_start in range(0, M, BLOCK_SIZE):
        m = m_start + tl.arange(0, BLOCK_SIZE)
        mask = m < M
        # x[n, m, k] = x_ptr[n * M * K + m * K + k]
        vals = tl.load(x_ptr + n * M * K + m * K + k, mask=mask, other=0.0)
        # erf(val) == 0 iff val == 0, so check val != 0
        nonzero = (vals != 0.0).to(tl.int32)
        any_nonzero = tl.maximum(any_nonzero, tl.max(nonzero, axis=0))

    tl.store(out_ptr + n * K + k, any_nonzero)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, M, K = x.shape
        out = torch.empty((N, K), dtype=torch.int32, device=x.device)

        BLOCK_SIZE = 64
        grid = (N, K)
        _erf_any_kernel[grid](x, out, N, M, K, BLOCK_SIZE=BLOCK_SIZE)

        return out.to(torch.bool)
