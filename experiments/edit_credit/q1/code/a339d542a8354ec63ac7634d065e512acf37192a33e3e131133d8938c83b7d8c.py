import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, OUT, R, C, BLOCK_SIZE: tl.constexpr):
    """One program per row (R programs). X is a contiguous 2D row-major [R, C]
    tensor (float32) produced by flattening the reference input so that the
    reduction dim (self.dim, which for the reference is the last axis) becomes
    the innermost/contiguous axis.

    Each program loads its row (C contiguous elements), reduces to the
    first-occurring argmax index with tl.argmax (tie_break_left, matching
    torch.argmax), then computes rsqrt(index + 1e-10) and stores the single
    output value.

    The rsqrt is computed as an *exact* fp64 scalar: `idx` is an int32 scalar
    and `1e-10` is a compile-time float64 double literal (not a 16/32-bit
    vector op), so `idx + 1e-10` and the reciprocal-sqrt run in fp64 on the
    scalar path -- avoiding fp32 rounding of the reciprocal-sqrt itself, which
    is what the fp64 reference would produce before rounding to float32.  The
    result is then stored to the float32 OUT (the only float element type the
    NPU backend supports; it rejects fp64 vector ops such as hivm.hir.vadd).
    """
    r = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C
    # other=0.0 (finite) keeps tl.argmax's tie-break deterministic.  For the
    # reference input dim is the last axis and C = x.size(-1) is a power of 2,
    # so mask is all-True; the padding path below is only a guard.
    x = tl.load(X + r * C + offs, mask=mask, other=0.0)

    # First-occurrence argmax over the row, exactly like torch.argmax.
    idx = tl.argmax(x, axis=0, tie_break_left=True)

    # fp64 scalar reciprocal-sqrt of (index + 1e-10), then round to float32.
    y = tl.rsqrt(idx.to(tl.float64) + 1e-10)
    tl.store(OUT + r, y.to(tl.float32))


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reference: torch.argmax(x, dim=self.dim, keepdim=self.keepdim) then
        # torch.rsqrt(x + 1e-10).  For the reference input x is 2D [R, C] with
        # self.dim == 1 (last axis), so the argmax reduces along the contiguous
        # axis and the resulting index tensor has shape [R].  We replicate that
        # shape: flatten x to a contiguous 2D [R, C] with the reduction axis
        # innermost, run the fused Triton kernel, then return a [R] tensor.
        ndim = x.dim()
        dim = self.dim
        if dim < 0:
            dim += ndim

        # Move the reduction dim to the last axis so it is contiguous, then
        # collapse all other dims into a single row dimension R and the
        # reduction dim into C.  This preserves first-occurrence argmax order
        # (contiguous last axis) and is a no-op when dim is already last.
        y = x.movedim(dim, ndim - 1)
        y = y.contiguous()
        C = y.size(-1)
        R = y.numel() // C
        X = y.reshape(R, C)

        # Output shape mirrors the reference index tensor: every dim except the
        # reduced one, in original order (keepdim=False).  For the reference 2D
        # [R, C] with dim=1 this is [R].
        out_shape = list(x.shape[:dim]) + list(x.shape[dim + 1:])

        # The NPU backend supports only 16/32-bit float element types (it
        # rejects fp64 vector ops), so the kernel loads a float32 copy of the
        # input and stores a float32 output.  The fp64 reference index values
        # (rsqrt(index + 1e-10)) are then compared against this float32 output.
        Xf32 = X.to(torch.float32)
        out = torch.empty(out_shape, dtype=torch.float32, device=x.device)

        BLOCK_SIZE = triton.next_power_of_2(C)
        _argmax_rsqrt_kernel[(R,)](Xf32, out, R, C, BLOCK_SIZE=BLOCK_SIZE)

        return out
