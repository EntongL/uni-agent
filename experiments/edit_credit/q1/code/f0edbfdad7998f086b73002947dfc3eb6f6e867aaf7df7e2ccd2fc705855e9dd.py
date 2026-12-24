import torch
import torch.nn as nn
import triton
import triton.language as tl


# NPU (BiSheng HIR) constraint notes:
#  * tl.argmax/tl.argmin emit 'hfusion.isnan', unsupported for fp64 (and any f64).
#  * fp64 arithmetic ops (e.g. 'hivm.hir.vadd') are unsupported; only i16/i32/
#    f16/f32/i64 element types are allowed.
# => the kernel runs entirely in fp32/i32 and the reference's float64 output is
#    produced by an exact fp32->fp64 upcast on the host.
@triton.jit
def _argmax_rsqrt_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
):
    # Per row: first-wins argmax along dim=1, then rsqrt(idx + 1e-10) in fp32.
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float("-inf"))  # fp32
    mx = tl.max(vals, 0)
    # first index attaining the max == min(offs where vals == mx)  (first-wins, torch semantics)
    idx = tl.min(tl.where(vals == mx, offs, tl.full((), N, tl.int32)), 0)
    out = (1.0 / tl.sqrt(idx.to(tl.float32) + 1e-10)).to(tl.float32)
    tl.store(out_ptr + row, out)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        M, N = x.shape
        out32 = torch.empty((M, 1), dtype=torch.float32, device=x.device)
        BLOCK_N = triton.next_power_of_2(N)
        _argmax_rsqrt_kernel[(M,)](x, out32, M, N, BLOCK_N=BLOCK_N)
        # reference: rsqrt(int64 + 1e-10) -> float64.  Upcast fp32 result to fp64.
        return out32.to(torch.float64)
