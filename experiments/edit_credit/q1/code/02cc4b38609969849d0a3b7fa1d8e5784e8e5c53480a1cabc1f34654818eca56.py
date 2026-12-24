import torch
import triton
import triton.language as tl


@triton.jit
def _isnan_isin_kernel(
    X, Y, TEN, OUT,
    x_numel, y_len,
    BLOCK_SIZE: tl.constexpr,
    YBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offs = block_start + tl.arange(0, BLOCK_SIZE)
    mask_x = offs < x_numel

    x = tl.load(X + offs, mask=mask_x, other=0.0)

    # isnan of self.tensor at the same flattened position (NaN != NaN)
    ten = tl.load(TEN + offs, mask=mask_x, other=0.0)
    ten_nan = (ten != ten)

    # isin: is x in y? Loop over y lanes (YBLOCK >= y_len, power of two).
    eq_any = tl.zeros([BLOCK_SIZE], dtype=tl.int1)
    for j in tl.range(0, YBLOCK):
        valid_lane = (j < y_len)
        yv = tl.load(Y + j, mask=valid_lane, other=0.0)
        match = (x == yv) & valid_lane
        eq_any = eq_any | match

    res = eq_any | ten_nan
    res = tl.where(mask_x, res, False)
    tl.store(OUT + offs, res, mask=mask_x)


class ModelNew(torch.nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = torch.nn.Parameter(torch.randn(tensor_shape))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        ten = self.tensor.contiguous()
        y = y.contiguous()

        x_numel = x.numel()
        y_len = int(y.numel())

        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)

        BLOCK_SIZE = 1024
        # next_power_of_2 returns >=1 for any non-negative input, so no clamp needed.
        YBLOCK = int(triton.next_power_of_2(y_len))
        if YBLOCK < 1:
            YBLOCK = 1

        grid = (triton.cdiv(x_numel, BLOCK_SIZE),)
        _isnan_isin_kernel[grid](
            x, y, ten, out,
            x_numel, y_len,
            BLOCK_SIZE=BLOCK_SIZE,
            YBLOCK=YBLOCK,
        )
        return out
