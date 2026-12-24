import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _bn_cat_kernel(x1_ptr, x2_ptr, out_ptr,
                    B, C1, HW, C12,
                    BLOCK_HW: tl.constexpr):
    n = tl.num_programs(0)
    pid0 = tl.program_id(0)
    for base in range(pid0, B * C12 * HW, n):
        c = base // HW
        hw = base % HW
        if c < C1:
            val = tl.load(x1_ptr + base)
        else:
            val = tl.load(x2_ptr + (base - C1 * HW))
        tl.store(out_ptr + base, val)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(num_features1)
        self.bn2 = nn.BatchNorm2d(num_features2)

    def forward(self, x1, x2):
        y1 = self.bn1(x1)
        y2 = self.bn2(x2)
        B, C1, H, W = x1.shape
        C2 = x2.shape[1]
        C12 = C1 + C2
        HW = H * W
        out = torch.empty((B, C12, H, W), device=x1.device, dtype=x1.dtype)
        grid = (256,)
        _bn_cat_kernel[grid](
            y1, y2, out,
            B, C1, HW, C12,
            BLOCK_HW=1,
            num_warps=1,
        )
        return out
