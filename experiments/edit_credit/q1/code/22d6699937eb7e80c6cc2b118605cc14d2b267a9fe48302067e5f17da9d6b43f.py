import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Y, K, R,
                         EPS: tl.constexpr,
                         BLK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLK)
    xrow = X + row * K
    mask = offs < R
    x = tl.load(xrow + offs, mask=mask, other=float("-inf"))
    am = tl.argmax(x, 0)
    # first-occurrence tie-break (matches torch.argmax returning the first max)
    mval = tl.max(x, 0)
    eq = (x == mval)
    cnt = tl.sum(((eq) & (offs < am)).to(tl.int32), 0)
    if cnt > 0:
        am = tl.sum(tl.minimum(eq.to(tl.int32) * offs.to(tl.int32), offs.to(tl.int32)), 0).to(tl.int32)
    res = tl.rsqrt(tl.cast(am, tl.float32) + EPS)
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
        _argmax_rsqrt_kernel[(R,)](x, y, K, R, 1e-10, BLK)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    ref = Model(128, 1, True)(x)
    out = ModelNew(128, 1, True)(x)
    print("ref", ref.shape, "out", out.shape)
    print("maxdiff", (ref - out).abs().max().item())
    print("allclose", torch.allclose(ref, out))
