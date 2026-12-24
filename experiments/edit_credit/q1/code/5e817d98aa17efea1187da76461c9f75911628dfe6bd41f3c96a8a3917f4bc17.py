import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, N, factor_ptr, inv_ptr,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    factor = tl.load(factor_ptr)
    inv = tl.load(inv_ptr)
    for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # replicate torch.round(x, decimals=decimals):
        #   factor = 10 ** decimals ; round(x * factor) * (1 / factor)
        # round-half-to-even approximated by floor(xf + 0.5).
        xf = x * factor
        rounded = tl.floor(xf + 0.5)
        xr = rounded * inv
        # isinf via pure arithmetic: |xr| is finite only when xr == xr and
        # the reciprocal is finite.  For inf, 1/inf == 0 and xr != xr is
        # false, so we detect inf by (xr == xr) and (xr != 0) and
        # (1 / xr == 0) which is true only for inf (and for nan 1/nan is
        # nan, not 0).
        axr = tl.abs(xr)
        finite = xr == xr  # False for nan
        isinf = finite & (1.0 / axr == 0.0) & (axr != 0.0)
        tl.store(out_ptr + offs, isinf, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        N = x.numel()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        if N == 0:
            return out
        factor = 10.0 ** self.round_decimals
        factor_t = torch.tensor(factor, dtype=x.dtype, device=x.device)
        inv_t = torch.tensor(1.0 / factor, dtype=x.dtype, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, N, factor_t, inv_t, BLOCK=BLOCK)
        return out
