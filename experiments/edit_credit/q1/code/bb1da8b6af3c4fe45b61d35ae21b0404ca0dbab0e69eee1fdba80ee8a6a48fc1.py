import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _relu_tril_flat_kernel(X, Y, M, N, BLK: tl.constexpr):
    # Operator = relu(x) then torch.tril(x) on the 4-D tensor (B, C, M, N).
    #
    # torch.tril on a 4-D tensor masks only the trailing (M, N) matrix per
    # (b, c) block, keeping the lower triangle i >= j where i is the row
    # (last-2nd dim) and j is the col (last dim).  On the flat index
    #   e = (((b*C + c)*M + r)*N + cc)
    #   cc = e % N           # in-block col
    #   r  = (e // N) % M    # in-block row
    # keep relu(x) where r >= cc, i.e. relu(x) * (r >= cc).
    #
    # Each program covers one contiguous block of BLK flat elements:
    #   e = pid * BLK + idx
    # grid = numel // BLK.  All scalars are plain ints or scalar tensors from
    # tl.program_id / tl.arange; M, N are scalar tensors from x.shape.  No
    # .numel(), no list ops, no host loop, no .view inside the kernel.
    idx = tl.arange(0, BLK)
    pid = tl.program_id(0)
    e = pid * BLK + idx
    r = (e // N) % M
    cc = e % N
    keep = (r >= cc)
    x = tl.load(X + e)
    tl.store(Y + e, tl.maximum(x, 0.0) * keep)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        M = x.shape[-2]
        N = x.shape[-1]
        BLK = 2048
        numel = x.numel()
        grid = (numel // BLK,)
        _relu_tril_flat_kernel[grid](x, out, M, N, BLK=BLK)
        return out


if __name__ == "__main__":
    x = torch.randn(16, 32, 64, 64)
    ref = torch.tril(torch.relu(x))
    got = ModelNew()(x)
    print("close", torch.allclose(ref, got), "maxerr", (ref - got).abs().max().item())
