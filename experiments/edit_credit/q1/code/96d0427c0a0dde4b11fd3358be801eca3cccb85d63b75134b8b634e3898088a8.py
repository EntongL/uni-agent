import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _kernel_all_dim1(
    px, po,
    nD, nHW,
    BLK_HW: tl.constexpr,
):
    """
    x3: (B, D, HW) contiguous float32
    po: (B, HW) contiguous int8  (will be reinterpreted as bool)
    Computes: out[b, hw] = all_d( x3[b, d, hw] != 0 )
    """
    pb = tl.program_id(0)
    phw = tl.program_id(1)

    hw_off = phw * BLK_HW + tl.arange(0, BLK_HW)
    mhw = hw_off < nHW

    x_base = px + pb * (nD * nHW)
    o_base = po + pb * nHW

    acc = tl.full((BLK_HW,), 1, tl.int8)

    for di in tl.range(0, nD):
        ptrs = x_base + di * nHW + hw_off
        vals = tl.load(ptrs, mask=mhw, other=1.0)
        nz = (vals != 0.0).to(tl.int8)
        acc = acc * nz

    optrs = o_base + hw_off
    tl.store(optrs, acc, mask=mhw)


class ModelNew(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W = x.shape
        HW = H * W
        x3 = x.contiguous().view(B, D, HW)

        out_i8 = torch.empty(B, HW, dtype=torch.int8, device=x.device)

        BLK_HW = 512
        grid = (B, triton.cdiv(HW, BLK_HW))

        _kernel_all_dim1[grid](
            x3, out_i8,
            D, HW,
            BLK_HW=BLK_HW,
        )

        result = out_i8.view(torch.bool).view(B, 1, H, W)
        return result
