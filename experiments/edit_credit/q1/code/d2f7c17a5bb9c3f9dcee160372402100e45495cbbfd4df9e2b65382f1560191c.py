import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argmax_rsqrt_kernel(X, Y, R, K,
                         EPS: tl.constexpr,
                         BLOCK_R: tl.constexpr,
                         BLOCK_C: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R
    offs_r = r + tl.arange(0, BLOCK_R)
    offs_c = tl.arange(0, BLOCK_C)
    # 2D gather of the whole row-block x full column axis
    x = tl.load(X + offs_r[:, None] * K + offs_c[None, :],
                mask=(offs_r[:, None] < R) & (offs_c[None, :] < K),
                other=float("-inf"))
    # first-occurrence argmax along the column axis for every row
    mval = tl.max(x, 1)
    eq = (x == mval[:, None]).to(tl.int32)
    oi = offs_c[None, :].to(tl.int32)
    eoi = eq * oi
    first_idx = tl.min(eoi, 1)                      # smallest index of the max set per row
    am = tl.sum(tl.minimum(eoi, first_idx[:, None]), 1).to(tl.float32)
    res = tl.rsqrt(am + EPS)
    tl.store(Y + offs_r, res, mask=offs_r < R)


class ModelNew(nn.Module):
    def __init__(self, num_inputs: int, dim: int = 1, keepdim: bool = True):
        super().__init__()
        self.dim = dim
        self.keepdim = keepdim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        R = x.size(0)
        K = x.size(1)
        BLOCK_C = triton.next_power_of_2(K)
        if BLOCK_C < 16:
            BLOCK_C = 16
        BLOCK_R = 16
        grid = ((R + BLOCK_R - 1) // BLOCK_R,)
        y = torch.empty((R,), device=x.device, dtype=torch.float32)
        _argmax_rsqrt_kernel[grid](x, y, R, K, 1e-10, BLOCK_R, BLOCK_C)
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(64, 128)
    ref = Model(128, 1, True)(x)
    out = ModelNew(128, 1, True)(x)
    print("ref", ref.shape, "out", out.shape)
    print("maxdiff", (ref - out).abs().max().item())
    print("allclose", torch.allclose(ref, out))
