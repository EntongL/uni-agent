import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_log_softmax_kernel(X, OUT, M, C, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * C

    # Pass 1: clamp to [0,1] and find row max (for numerical stability).
    m = tl.full((), float("-inf"), dtype=tl.float32)
    for c0 in tl.range(0, C, BLOCK_SIZE):
        offs = c0 + tl.arange(0, BLOCK_SIZE)
        x = tl.load(base + offs, mask=offs < C, other=float("-inf")).to(tl.float32)
        x = tl.minimum(tl.maximum(x, 0.0), 1.0)
        m = tl.maximum(m, tl.max(x, axis=0))

    # Pass 2: clamp again, subtract max, compute logsumexp, write result.
    base_out = OUT + row * C
    for c0 in tl.range(0, C, BLOCK_SIZE):
        offs = c0 + tl.arange(0, BLOCK_SIZE)
        mask = offs < C
        x = tl.load(base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        x = tl.minimum(tl.maximum(x, 0.0), 1.0)
        x = x - m
        exp = tl.exp(x)
        s = tl.sum(exp, axis=0)
        y = x - tl.log(s)
        tl.store(base_out + offs, y.to(OUT.dtype.element_ty), mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x):
        orig_shape = x.shape
        M = x.shape[0]
        C = x.numel() // M
        out = torch.empty_like(x)
        grid = (M,)
        _clamp_log_softmax_kernel[grid](x, out, M, C, BLOCK_SIZE=128)
        return out.view(orig_shape)


if __name__ == "__main__":
    batch_size = 64
    in_features = 128
    out_features = 64
    x = torch.randn(batch_size, in_features)

    ref = nn.Linear(in_features, out_features)
    x2 = x.view(x.size(0), -1)
    x2 = torch.clamp(x2, min=0.0, max=1.0)
    x2 = torch.log_softmax(x2, dim=1)

    m = ModelNew(in_features, out_features)
    y = m(x)
    print("max diff:", (y - x2).abs().max().item())
