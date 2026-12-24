import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_dim1_keepdim_kernel(X, Y,
                              F, D2,
                              BLOCK_D2: tl.constexpr):
    n = tl.program_id(0)
    d1 = tl.program_id(1)

    d2 = tl.arange(0, BLOCK_D2)
    msk2 = d2 < D2

    # x layout: [N, F, D1, D2]; contiguous stride for (d1,d2) plane is D2
    # base for (n, g, d1): n*(F*D1*D2) + g*(D1*D2) + d1*D2
    xbase = n * (F * D1 * D2) + d1 * D2
    acc = tl.zeros((BLOCK_D2,), dtype=tl.float32)
    for g in tl.range(0, F):
        v = tl.load(X + xbase + g * (D1 * D2) + d2, mask=msk2, other=0.0)
        acc += v.to(tl.float32)
    acc = acc / F
    # y layout [N,1,D1,D2]; ybase = n*(D1*D2) + d1*D2
    ybase = n * (D1 * D2) + d1 * D2
    tl.store(Y + ybase + d2, acc, mask=msk2)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features

    def forward(self, x):
        N, F, D1, D2 = x.shape
        y = torch.empty((N, 1, D1, D2), device=x.device, dtype=torch.float32)
        B = 1
        while B < D2:
            B *= 2
        _mean_dim1_keepdim_kernel[(N, D1)](
            x, y,
            F, D2,
            BLOCK_D2=B,
        )
        return y
