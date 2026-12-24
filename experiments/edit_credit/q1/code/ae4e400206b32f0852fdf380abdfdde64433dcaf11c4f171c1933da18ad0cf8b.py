import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x1_ptr, w1_ptr, o1_ptr, x2_ptr, w2_ptr, o2_ptr,
                  rows1, cols1, rows2, cols2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # part 1: logical_or over weight_1 (rows1 x cols1), x1 broadcast along rows
    if pid < rows1:
        col = tl.arange(0, BLOCK)
        cmask = col < cols1
        x = tl.load(x1_ptr + col, mask=cmask, other=0)
        w = tl.load(w1_ptr + pid * cols1 + col, mask=cmask, other=0)
        res = (x != 0) | (w != 0)
        tl.store(o1_ptr + pid * cols1 + col, res.to(o1_ptr.dtype.element_ty), mask=cmask)
    else:
        r = pid - rows1
        col = tl.arange(0, BLOCK)
        cmask = col < cols2
        x = tl.load(x2_ptr + col, mask=cmask, other=0)
        w = tl.load(w2_ptr + r * cols2 + col, mask=cmask, other=0)
        tl.store(o2_ptr + r * cols2 + col, x - w, mask=cmask)


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        rows1, cols1 = self.weight_1.shape
        rows2, cols2 = self.weight_2.shape
        out1 = torch.empty((rows1, cols1), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((rows2, cols2), dtype=x2.dtype, device=x2.device)
        block = 128
        _fused_kernel[(rows1 + rows2,)](
            x1, self.weight_1, out1, x2, self.weight_2, out2,
            rows1, cols1, rows2, cols2, BLOCK=block)
        return out1, out2
