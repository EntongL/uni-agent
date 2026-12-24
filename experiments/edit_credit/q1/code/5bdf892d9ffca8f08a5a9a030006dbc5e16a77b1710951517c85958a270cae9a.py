import torch
import triton
import triton.language as tl


@triton.jit
def _isin_nan_kernel(
    X, Y, TEN, OUT,
    n_elem, n_y,
    BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr,
):
    pid = tl.program_id(0)
    base = pid * BLOCK_X
    offs = base + tl.arange(0, BLOCK_X)
    m_x = offs < n_elem

    xv = tl.load(X + offs, mask=m_x, other=0.0)

    yoffs = tl.arange(0, BLOCK_Y)
    m_y = yoffs < n_y
    # gather y values; promote to x's float domain for equality compare
    yv_raw = tl.load(Y + yoffs, mask=m_y, other=0)
    yv = yv_raw.to(xv.dtype)

    # per-element: does xv[i] equal any valid y[j]?
    hit = (xv[:, None] == yv[None, :]) & m_y[None, :]
    isin_b = tl.max(hit.to(tl.int8), 1).to(tl.int1)

    tv = tl.load(TEN + offs, mask=m_x, other=0.0)
    nan_b = (tv != tv)  # True iff NaN (IEEE-754); +inf/-inf equal themselves

    out_b = isin_b | nan_b
    tl.store(OUT + offs, out_b.to(OUT.dtype.element_ty), mask=m_x)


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
        n_y = y1.numel()

        BLOCK_X = 1024
        BLOCK_Y = max(triton.next_power_of_2(int(n_y)), 2)

        grid = (triton.cdiv(n_elem, BLOCK_X),)
        _isin_nan_kernel[grid](
            x3, y1, t3, out,
            n_elem, n_y,
            BLOCK_X=BLOCK_X, BLOCK_Y=BLOCK_Y,
        )
        return out
