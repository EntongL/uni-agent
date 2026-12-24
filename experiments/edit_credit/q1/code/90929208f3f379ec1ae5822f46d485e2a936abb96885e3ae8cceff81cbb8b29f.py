import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _div_copy_kernel(
    x_ptr, out_ptr,
    n_elements,
    divisor,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLK + tl.arange(0, BLK)
    mask = off < n_elements
    val = tl.load(x_ptr + off, mask=mask)
    val = val / divisor
    tl.store(out_ptr + off, val, mask=mask)


@triton.jit
def _fill_kernel(
    t_ptr, out_ptr,
    out_offset, C, H, W, seg_total,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    HW = H * W
    off = pid * BLK + tl.arange(0, BLK)
    mask = off < seg_total
    c = ((off % (C * HW)) // HW).to(tl.int32)
    hw = (off % HW).to(tl.int32)
    val = tl.load(t_ptr + c * HW + hw, mask=mask)
    tl.store(out_ptr + out_offset + off, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, channels, divisor, tensor1_shape, tensor2_shape):
        super().__init__()
        self.tensor1 = nn.Parameter(torch.randn(tensor1_shape))
        self.tensor2 = nn.Parameter(torch.randn(tensor2_shape))
        self.channels = channels
        self.divisor = divisor

    def forward(self, x):
        B, Cx, H, W = x.shape
        C1 = self.channels - Cx
        C2 = self.channels - Cx - C1
        CxHW = Cx * H * W
        C1HW = C1 * H * W
        C2HW = C2 * H * W
        out = torch.empty((B, Cx + C1 + C2, H, W), device=x.device, dtype=x.dtype)

        BLK = 1024

        # Segment 1: x / divisor (contiguous prefix of the output)
        _div_copy_kernel[(triton.cdiv(CxHW, BLK),)](
            x, out,
            CxHW,
            self.divisor,
            BLK=BLK,
        )

        # Segments 2 and 3: broadcast tensor1 / tensor2 rows (only when non-empty)
        if C1HW > 0:
            _fill_kernel[(triton.cdiv(C1HW, BLK),)](
                self.tensor1, out,
                CxHW, C1, H, W, C1HW,
                BLK=BLK,
            )
        if C2HW > 0:
            _fill_kernel[(triton.cdiv(C2HW, BLK),)](
                self.tensor2, out,
                CxHW + C1HW, C2, H, W, C2HW,
                BLK=BLK,
            )

        return out
