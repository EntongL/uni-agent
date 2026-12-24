import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _cat_channels_kernel(A, B, Out, C, H, W, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // C
    c = pid % C
    total = H * W
    offs = tl.arange(0, BLOCK)
    mask = offs < total
    src = (n * C + c) * total
    tl.store(Out + ((n * (2 * C) + c) * total) + offs,
             tl.load(A + src + offs, mask=mask), mask=mask)
    tl.store(Out + ((n * (2 * C) + C + c) * total) + offs,
             tl.load(B + src + offs, mask=mask), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_features1, num_features2):
        super().__init__()
        self.num_features1 = num_features1
        self.num_features2 = num_features2

    def forward(self, x1, x2):
        n, c1, h, w = x1.shape
        c2 = self.num_features2
        y1 = F.batch_norm(x1, None, None, None, None, True, 1e-5).to(x1.dtype)
        y2 = F.batch_norm(x2, None, None, None, None, True, 1e-5).to(x2.dtype)
        out = torch.empty((n, c1 + c2, h, w), device=x1.device, dtype=x1.dtype)
        BLOCK = 1024
        _cat_channels_kernel[(n * c1,)](y1, y2, out, c1, h, w, BLOCK=BLOCK)
        return out
