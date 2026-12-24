import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tanh_hardswish_kernel(X, H, N, BM: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BM + tl.arange(0, BM)
    mask = off < N
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    # tanh(x) = 2*sigmoid(x) - 1
    t = 2.0 * tl.sigmoid(x) - 1.0
    # hardswish(t) = t * clamp(t + 3, 0, 6) / 6
    g = tl.minimum(tl.maximum(t + 3.0, 0.0), 6.0)
    h = (t * g) * (1.0 / 6.0)
    tl.store(H + off, h.to(X.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.tanh = nn.Tanh()
        self.hardswish = nn.Hardswish()
        self.linear = nn.Linear(in_features, in_features)

    def forward(self, x):
        # Keep the original (2D) shape so nn.Linear sees in_features on the
        # last dim; only the contiguous flattened buffer is fused in Triton.
        orig_shape = x.shape
        xf = x.reshape(-1)
        N = xf.numel()
        h = torch.empty_like(xf)
        _tanh_hardswish_kernel[(triton.cdiv(N, 1024),)](xf, h, N, BM=1024)
        # Reshape back to the original rank before the matmul (aten::linear).
        h2d = h.reshape(orig_shape)
        out = self.linear(h2d)
        return out
