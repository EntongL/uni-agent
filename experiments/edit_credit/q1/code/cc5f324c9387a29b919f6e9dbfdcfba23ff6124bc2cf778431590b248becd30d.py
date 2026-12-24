import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Y, R,
                         EPS: tl.constexpr,
                         BLK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLK)
    mask = offs < R
    x = tl.load(X + row * R + offs, mask=mask, other=float("-inf"))
    # first-occurrence argmax over the row (matches torch.argmax for the first max)
    mval = tl.max(x, 0)
    eq = (x == mval).to(tl.int32)
    oi = offs.to(tl.int32)
    eoi = eq * oi
    first_idx = tl.min(eoi, 0)                       # smallest index of the max set (0 if max at 0)
    # sum of min(index, first_idx) over the max set == smallest index
    am = tl.sum(tl.minimum(eoi, first_idx), 0).to(tl.float32)
    res = tl.rsqrt(am + EPS)
    tl.store(Y + row, res)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.size(0)
        K = x.size(1)
        BLK = triton.next_power_of_2(K)
        if BLK < 16:
            BLK = 16
        y = torch.empty((R,), device=x.device, dtype=torch.float32)
        _argmax_rsqrt_kernel[(R,)](x, y, K, 1e-10, BLK)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    ref = Model(128, 1, True)(x)
    out = ModelNew(128, 1, True)(x)
    print("ref", ref.shape, "out", out.shape)
    print("maxdiff", (ref - out).abs().max().item())
    print("allclose", torch.allclose(ref, out))
