import torch
import triton
import triton.language as tl


@triton.jit
def _isin_nan_kernel(
    x_ptr, y_ptr, t_ptr, out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
    MAXY: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    m = offs < N

    xv = tl.load(x_ptr + offs, mask=m, other=0.0)
    tv = tl.load(t_ptr + offs, mask=m, other=0.0)

    # NaN test via IEEE x != x identity (portable on Ascend; no tl.math.isnan / tl.bool)
    isnan_t = (tv != tv)                       # bool [BLOCK]

    # membership: y already cast to x float dtype on host and inf-padded to MAXY,
    # so padded lanes never equal a finite x value. Fully 1D, no cross-axis reduce.
    # Seed accumulator with an always-False compare (x == NaN) -> correct bool dtype.
    acc = (xv == float("nan"))                 # bool [BLOCK], always False
    for j in tl.static_range(MAXY):
        yj = tl.load(y_ptr + j)                # scalar float, inf for padded lanes
        acc = acc | (xv == yj)                 # bool [BLOCK]

    res = acc | isnan_t                        # bool [BLOCK]
    tl.store(out_ptr + offs, res, mask=m)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xf = x.contiguous()
        tf = self.tensor.contiguous()
        N = xf.numel()

        xdtype = xf.dtype
        yflat = y.reshape(-1)
        ylen = int(yflat.numel())
        # next power-of-two >= ylen; ylen >= 1 for a valid test-element tensor
        MAXY = 1
        while MAXY < ylen:
            MAXY *= 2

        # Cast y to x's dtype and inf-pad to MAXY so masked lanes never match finite x.
        ysrc = yflat.to(xdtype)
        ybuf = torch.empty(MAXY, device=xf.device, dtype=xdtype)
        ybuf.fill_(float("inf"))
        if ylen > 0:
            ybuf[:ylen].copy_(ysrc)

        out = torch.empty(xf.shape, device=xf.device, dtype=torch.bool)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)
        _isin_nan_kernel[grid](
            xf, ybuf, tf, out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
            MAXY=MAXY,
        )
        return out.reshape(x.shape)
