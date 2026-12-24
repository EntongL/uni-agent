import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_kernel(x1_ptr, w1_ptr, out1_ptr, x2_ptr, w2_ptr, out2_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x2 = tl.load(x2_ptr + col)
    w2 = tl.load(w2_ptr + row * BLOCK + col)
    tl.store(out2_ptr + row * BLOCK + col, x2 - w2)
    if row == 0:
        x1 = tl.load(x1_ptr + col)
        w1 = tl.load(w1_ptr + col)
        tl.store(out1_ptr + col, (x1 != 0) | (w1 != 0))


class ModelNew(nn.Module):
    def __init__(self, in_features_1, in_features_2, out_features):
        super().__init__()
        self.weight_1 = nn.Parameter(torch.randn(out_features, in_features_1))
        self.weight_2 = nn.Parameter(torch.randn(out_features, in_features_2))

    def forward(self, x1, x2):
        w1 = self.weight_1
        w2 = self.weight_2
        out1 = torch.empty((w1.shape[0], x1.numel()), dtype=x1.dtype, device=x1.device)
        out2 = torch.empty((w2.shape[0], x2.numel()), dtype=x2.dtype, device=x2.device)
        _fused_kernel[(w2.shape[0],)](x1, w1, out1, x2, w2, out2, BLOCK=x2.numel())
        return out1, out2
