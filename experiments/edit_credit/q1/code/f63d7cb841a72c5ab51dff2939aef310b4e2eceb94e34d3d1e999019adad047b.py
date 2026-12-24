import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(x_ptr, out_ptr, N, decimals,
                        BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        # replicate torch.round(x, decimals=decimals):
        #   factor = 10 ** decimals ; round(x * factor) / factor
        # torch.round uses round-half-to-even, matched by libdevice.round.
        factor = 10.0 ** decimals
        xf = x * factor
        rounded = tl.extra.libdevice.round(xf)
        xr = rounded / factor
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
        BLOCK = 1024
        grid = (256,)
        _round_isinf_kernel[grid](x, out, N, self.round_decimals, BLOCK=BLOCK)
        return out
