import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_isin_kernel(
    X, Y, TEN, OUT,
    n_elements,          # total flattened elements of X / TEN
    n_y,                 # number of values in Y
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_SIZE
    offs = base + tl.arange(0, BLOCK_SIZE)
    row_mask = offs < n_elements

    xv = tl.load(X + offs, mask=row_mask, other=0.0)
    ten_v = tl.load(TEN + offs, mask=row_mask, other=0.0)

    # NaN is the unique float value unequal to itself.
    nan_mask = (ten_v != ten_v)

    # isin(xv, y): any over y of (xv == y_scalar). Scalar-loop over the (tiny) y.
    match_any = tl.zeros((BLOCK_SIZE,), dtype=tl.int1)
    for yb in tl.range(0, n_y):
        yv = tl.load(Y + yb)
        eq = (xv == yv) & row_mask
        match_any = match_any | eq

    res = match_any | nan_mask
    tl.store(OUT + offs, res, mask=row_mask)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_in = x.contiguous()
        ten_in = self.tensor.contiguous()
        y_in = y.reshape(-1).contiguous()

        out = torch.empty(x_in.shape, dtype=torch.bool, device=x_in.device)

        n_elements = x_in.numel()
        n_y = y_in.numel()

        BLOCK_SIZE = 1024
        nprog = triton.cdiv(n_elements, BLOCK_SIZE)
        grid = (nprog,)

        _isnan_isin_kernel[grid](
            x_in, y_in, ten_in, out,
            n_elements, n_y,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
