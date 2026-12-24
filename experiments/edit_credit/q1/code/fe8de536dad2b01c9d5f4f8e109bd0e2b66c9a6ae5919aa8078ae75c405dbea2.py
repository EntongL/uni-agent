import torch
import triton
import triton.language as tl


# Sum over `dim` (0 or 1) of a contiguous 2D tensor, writing the 1-D result.
# out[c] = sum_r x[r, c]  for dim == 0
# out[r] = sum_c x[r, c]  for dim == 1
# Each program reduces one whole output element with a vectorized inner axis and
# a scalar outer axis, so no atomics or partial-accumulation are needed.
@triton.jit
def _sum2d_dim0_kernel(X, OUT, R, C, BLOCK: tl.constexpr):
    c = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK)
    mask = offs_r < R
    base = X + c  # X is contiguous, x[r, c] is at r * C + c
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for r0 in tl.range(0, R, BLOCK):
        rr = r0 + offs_r
        v = tl.load(base + rr * C, mask=(rr < R), other=0.0)
        acc += v
    tl.store(OUT + c, tl.sum(acc, axis=0))


@triton.jit
def _sum2d_dim1_kernel(X, OUT, R, C, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    offs_c = tl.arange(0, BLOCK)
    base = X + r * C
    acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    for c0 in tl.range(0, C, BLOCK):
        cc = c0 + offs_c
        v = tl.load(base + cc, mask=(cc < C), other=0.0)
        acc += v
    tl.store(OUT + r, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = dim
        if dim is None:
            raise ValueError("ModelNew requires a concrete reduction dim (0 or 1)")

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        dim = self.dim
        if dim == 0:
            out = torch.empty((C,), device=x.device, dtype=x.dtype)
            _sum2d_dim0_kernel[(C,)](x, out, R, C, BLOCK=256)
        else:
            out = torch.empty((R,), device=x.device, dtype=x.dtype)
            _sum2d_dim1_kernel[(R,)](x, out, R, C, BLOCK=256)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    m = ModelNew(x.shape, 0)
    y = m(x)
    ref = torch.clone(torch.sum(x, dim=0))
    print("shape", tuple(y.shape), "max abs err", (y - ref).abs().max().item())
