import torch
import triton
import triton.language as tl


@triton.jit
def _std_addcmul_kernel(X, OUT, B, C, HW, CW, CHW, TROW: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    HWc = HW * C
    row_off = tl.arange(0, TROW)
    tile_off = tl.arange(0, TILE)
    rmask = row_off < C
    for base in range(pid, HWc, nprogs * TROW):
        # base = b*HWc + c0*HW ; this program covers rows [base, base + C*HW)
        r = base + row_off * HW                 # C rows
        b = r // HWc
        c = (r // HW) % C
        hw = r % HW
        # data-driven 2-D gather: gather_x[i, j] = x[b, c_i, hw_j] (j in [0,TILE))
        gather = b * CHW + c * CW + hw + tile_off
        gather_x = tl.load(X + gather, mask=tile_off < HW, other=0.0).to(tl.float32)
        mean = tl.sum(gather_x, 1) / HW.to(tl.float32)
        d = gather_x - mean[:, None]
        var = tl.sum(d * d, 1) / (HW - 1).to(tl.float32)
        std = tl.sqrt(var)
        std_b = std[:, None] + std[:, None] * gather_x
        tl.store(OUT + gather, std_b, mask=tile_off < HW)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super().__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        B, C, H, W = x.shape
        HW = H * W
        CW = HW            # stride of channel axis
        CHW = C * HW       # stride of batch axis
        out = torch.empty_like(x)
        TROW = triton.next_power_of_2(C)
        TILE = triton.next_power_of_2(HW)
        _std_addcmul_kernel[(256,)](x, out, B, C, HW, CW, CHW, TROW=TROW, TILE=TILE)
        return out
