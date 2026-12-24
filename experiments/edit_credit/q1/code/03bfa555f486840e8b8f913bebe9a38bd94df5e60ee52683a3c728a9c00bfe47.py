import torch
import triton
import triton.language as tl


@triton.jit
def _isin_nan_kernel(
    X, Y, TEN, OUT,
    n_elem, n_y,
    BLOCK_X: tl.constexpr, NY: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_X + tl.arange(0, BLOCK_X)
    mx = offs < n_elem

    xv = tl.load(X + offs, mask=mx, other=0.0)

    # OR-reduce exact membership of xv against each (valid) y entry.
    # NY is a compile-time power-of-two >= n_y; out-of-range j masked by (j < n_y).
    acc = tl.zeros([BLOCK_X], dtype=tl.int1)
    for j in range(NY):
        yj = tl.load(Y + j)                      # NY >= n_y keeps this in-bounds
        eq = (xv == yj.to(xv.dtype)) & (j < n_y)  # scalar (j<n_y) broadcasts
        acc = acc | eq

    tv = tl.load(TEN + offs, mask=mx, other=0.0)
    nanb = (tv != tv)                            # True iff NaN (IEEE-754)

    outb = acc | nanb
    tl.store(OUT + offs, outb.to(OUT.dtype.element_ty), mask=mx)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        x3 = x.contiguous()
        t3 = self.tensor.contiguous()
        y1 = y.reshape(-1).contiguous()

        n_elem = x3.numel()
        n_y = int(y1.numel())

        BLOCK_X = 1024
        NY = triton.next_power_of_2(n_y)
        if NY < 1:
            NY = 1

        grid = (triton.cdiv(n_elem, BLOCK_X),)
        _isin_nan_kernel[grid](
            x3, y1, t3, out,
            n_elem, n_y,
            BLOCK_X=BLOCK_X, NY=NY,
        )
        return out
