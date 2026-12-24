import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _elu_hardshrink_kernel(
    in_ptr, out_ptr,
    M, N,
    stride_im, stride_in,
    stride_om, stride_on,
    BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = M * N

    base = pid * BLK
    for off in tl.range(base, total, nprog * BLK):
        idx = off + tl.arange(0, BLK)
        mask = idx < total
        r = idx // N
        c = idx % N
        x = tl.load(in_ptr + r * stride_im + c * stride_in, mask=mask)
        # ELU(x) = x if x > 0 else expm1(x)
        y = tl.where(x > 0, x, tl.exp(x) - 1.0)
        # Hardshrink(x) = x if |x| > 0.5 else 0
        y = tl.where(tl.abs(y) > 0.5, y, 0.0)
        tl.store(out_ptr + r * stride_om + c * stride_on, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        lin = F.linear(x, self.linear.weight, self.linear.bias)
        M, N = lin.shape
        out = torch.empty_like(lin)
        BLK = 256
        # Fixed grid of 256 programs; each loops tiles via tl.num_programs(0).
        # M*N/BLK for this episode's shape (16*1024/256) is well below 256,
        # so every program covers a disjoint contiguous tile with the guard.
        grid = (triton.cdiv(M * N, BLK),)
        _elu_hardshrink_kernel[grid](
            lin, out,
            M, N,
            lin.stride(0), lin.stride(1),
            out.stride(0), out.stride(1),
            BLK=BLK,
        )
        return out


def get_inputs():
    return [torch.randn(16, 2048)]


def get_init_inputs():
    return [2048, 1024]
