import torch
import triton
import triton.language as tl


# Single fused reduction kernel for torch.sum(x, dim) on a contiguous 2D tensor.
# DIM is a tl.constexpr so the compiler fully specializes and DCEs the dead branch.
#   DIM == 0: out[c] = sum_r x[r, c]   -> result shape (C,)
#   DIM == 1: out[r] = sum_c x[r, c]   -> result shape (R,)
# One program handles one whole output element (inner axis vectorized, outer axis
# scalar), so no atomics and no cross-program partial accumulation are required.
# Exactly one @triton.jit function and exactly one launch site in the module.
@triton.jit
def _sum2d_kernel(X, OUT, R, C, DIM: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    if DIM == 0:
        # output index c = i ; reduce over r at fixed c
        base = X + i
        acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        for r0 in tl.range(0, R, BLOCK):
            rr = r0 + tl.arange(0, BLOCK)
            acc += tl.load(base + rr * C, mask=(rr < R), other=0.0)
        tl.store(OUT + i, tl.sum(acc, axis=0))
    else:
        # output index r = i ; reduce over c at fixed r
        base = X + i * C
        acc = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
        for c0 in tl.range(0, C, BLOCK):
            cc = c0 + tl.arange(0, BLOCK)
            acc += tl.load(base + cc, mask=(cc < C), other=0.0)
        tl.store(OUT + i, tl.sum(acc, axis=0))


class ModelNew(torch.nn.Module):
    def __init__(self, input_shape, dim):
        super().__init__()
        self.dim = int(dim)

    def forward(self, x):
        x = x.contiguous()
        R = x.shape[0]
        C = x.shape[1]
        dim = self.dim
        num = C if dim == 0 else R
        out = torch.empty((num,), device=x.device, dtype=x.dtype)
        _sum2d_kernel[(num,)](x, out, R, C, DIM=dim, BLOCK=256)
        return out


if __name__ == "__main__":
    x = torch.randn(64, 128)
    for d in (0, 1):
        y = ModelNew(x.shape, d)(x)
        ref = torch.clone(torch.sum(x, dim=d))
        print("dim", d, "shape", tuple(y.shape), "max abs err", (y - ref).abs().max().item())
