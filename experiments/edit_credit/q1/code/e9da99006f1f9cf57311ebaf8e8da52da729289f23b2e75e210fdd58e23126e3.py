import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _abs_isin_flat_kernel(XF, SET, OUTF,
                          TOTAL, K,
                          TILE: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    for base in range(pid * TILE, TOTAL, nprog * TILE):
        offs = base + tl.arange(0, TILE)
        mask = offs < TOTAL
        x = tl.load(XF + offs, mask=mask, other=0.0)
        x = tl.abs(x)

        found = tl.zeros((TILE,), dtype=tl.int8)
        for kb in range(0, K, BK):
            offs_k = kb + tl.arange(0, BK)
            k_mask = offs_k < K
            s = tl.load(SET + offs_k, mask=k_mask, other=0.0)
            eq = (x[:, None] == s[None, :])
            found = found + tl.max(tl.cast(eq, tl.int8), 1)

        tl.store(OUTF + offs, found > 0, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, bias_shape):
        super().__init__()
        self.isin_input = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        xf = x.reshape(-1)
        total = xf.numel()
        K = self.isin_input.shape[0]
        outf = torch.empty((total,), dtype=torch.bool, device=x.device)

        TILE = 128
        BK = 32
        grid = (256,)
        _abs_isin_flat_kernel[grid](xf, self.isin_input, outf, total, K,
                                    TILE=TILE, BK=BK)
        return outf.reshape(shape)
