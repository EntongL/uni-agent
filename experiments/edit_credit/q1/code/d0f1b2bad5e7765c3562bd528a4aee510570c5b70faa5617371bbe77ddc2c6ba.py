import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, N, factor, inv_factor,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # replicate torch.round(x, decimals=decimals):
        #   factor = 10 ** decimals ; round(x * factor) * (1 / factor)
        # torch.round uses round-half-to-even, matched by libdevice.round.
        xf = x * factor
        rounded = tl.extra.libdevice.round(xf)
        xr = rounded * inv_factor
        isinf = (tl.extra.libdevice.isinf(xr) | tl.extra.libdevice.isnan(xr)).to(tl.int1)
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
        inv_factor = 1.0 / factor
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, N, factor, inv_factor, BLOCK=BLOCK)
        return out
