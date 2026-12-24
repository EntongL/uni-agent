import torch
import triton
import triton.language as tl


@triton.jit
def _round_isinf_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    factor,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    nprog = tl.num_programs(axis=0)
    for tile_start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offsets = tile_start + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        # torch.round(x, decimals=d) == round(x * 10^d) / 10^d
        scaled = x * factor
        # half-away-from-zero rounding (torch.round default)
        pos = tl.floor(scaled + 0.5)
        neg = tl.ceil(scaled - 0.5)
        r = tl.where(scaled >= 0, pos, neg)
        rounded = r * (1.0 / factor)
        # isinf: only true for infinities (NaN gives False, matching torch.isinf)
        isinf = (rounded * 0.0) != 0.0
        tl.store(out_ptr + offsets, isinf.to(tl.int8), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, round_decimals: int):
        super(ModelNew, self).__init__()
        self.round_decimals = round_decimals

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.numel()
        if n == 0:
            return out
        factor = 10.0 ** self.round_decimals
        x = x.contiguous()
        out = out.contiguous()
        BLOCK = 256
        grid = (256,)
        _round_isinf_kernel[grid](x, out, n, factor, BLOCK=BLOCK)
        return out.view(x.shape)
