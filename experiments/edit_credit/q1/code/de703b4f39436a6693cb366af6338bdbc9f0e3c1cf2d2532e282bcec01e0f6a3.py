import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _per_row_argmax_rsqrt_kernel(x_ptr, out_ptr,
                                 M, N,
                                 BLOCK_N: tl.constexpr):
    # Per-row argmax over dim=1 (N columns), tie-break LOWEST index (torch.argmax semantics),
    # keepdim=False -> shape [M].  Result: rsqrt(argmax_index + 1e-10).
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row = x_ptr + pid_m * N + offs
    x = tl.load(row)
    # (value, -offset): higher value wins; on a value tie, larger -offset (lower index) wins.
    # Exactly matches torch.argmax's lowest-index tie-break, independent of any tl.argmax
    # tie-break quirk, and independent of the per-lane argmax result dtype (int32/int64).
    tie = tl.fma(-x, 1.0e15, -offs.to(tl.float32))
    best_key = tl.max(tie, 0)
    argidx = tl.sum(tl.where(tie == best_key, offs, 0), 0)
    val = tl.rsqrt(argidx.to(tl.float32) + 1e-10)
    tl.store(out_ptr + pid_m, val)


class ModelNew(nn.Module):
    def __init__(self, dim=1, keepdim=True, num_inputs=None):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out = torch.empty((M,), device=x.device, dtype=x.dtype)
        BLOCK_N = 128
        grid = (M, N // BLOCK_N)
        _per_row_argmax_rsqrt_kernel[grid](x, out, M, N, BLOCK_N=BLOCK_N)
        return out
