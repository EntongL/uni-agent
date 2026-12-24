import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _matmul_min_kernel(X, W, Out,
                        BATCH: tl.constexpr, IN_F: tl.constexpr, OUT_F: tl.constexpr):
    # single program computes the whole [BATCH, OUT_F] result then min along dim 1
    # load X [BATCH, IN_F] and W [IN_F, OUT_F]
    offs_b = tl.arange(0, BATCH)
    offs_i = tl.arange(0, IN_F)
    offs_o = tl.arange(0, OUT_F)

    x = tl.load(X + offs_b[:, None] * IN_F + offs_i[None, :])
    w = tl.load(W + offs_i[:, None] * OUT_F + offs_o[None, :])

    result = tl.min(tl.dot(x, w), 1)
    tl.store(Out + offs_b, result)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, out_features))
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        batch_size = x.shape[0]
        out = torch.empty(batch_size, device=x.device, dtype=x.dtype)
        grid = (1,)
        _matmul_min_kernel[grid](x, self.weight, out,
                                 BATCH=batch_size, IN_F=self.in_features, OUT_F=self.out_features)
        return out
