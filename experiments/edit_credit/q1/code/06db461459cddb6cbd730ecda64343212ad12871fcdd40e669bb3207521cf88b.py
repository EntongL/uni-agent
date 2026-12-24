import torch
import triton
import triton.language as tl

PI64 = 3.141592653589793115997963468544185161590576171875


@triton.jit
def _argmax_sinc_kernel(X, OUT, NROW, NCOL, ROWPITCH, PI, BLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
    mask = offs_n < NCOL
    base = X + pid_m * ROWPITCH
    x0 = tl.load(base + offs_n, mask=mask, other=float("-inf"))
    x1 = tl.load(base + NCOL + offs_n, mask=mask, other=float("-inf"))
    x2 = tl.load(base + 2 * NCOL + offs_n, mask=mask, other=float("-inf"))

    # strict '>' keeps the first (lowest channel) on exact ties, matching torch.argmax
    cur_v = x0
    cur_i = tl.zeros_like(offs_n, dtype=tl.int32)
    b1 = x1 > cur_v
    cur_v = tl.where(b1, x1, cur_v)
    cur_i = tl.where(b1, 1, cur_i)
    b2 = x2 > cur_v
    cur_v = tl.where(b2, x2, cur_v)
    cur_i = tl.where(b2, 2, cur_i)

    a = tl.cast(cur_i, tl.float64)
    c64, s64 = tl.sincos(a * PI)
    num = tl.where(a == 0.0, 1.0, s64)
    den = tl.where(a == 0.0, 1.0, a * PI)
    res = num / den

    o = OUT + pid_m * (NROW * NCOL) + offs_n
    tl.store(o, res, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.contiguous()
        x2d = x.view(B, C * H * W)
        out = torch.empty((B, H, W), dtype=torch.float32, device=x.device)
        NROW = H * W
        NCOL = C
        ROWPITCH = C * H * W
        BLOCK = triton.next_power_of_2(NCOL)
        grid = (B, triton.cdiv(NROW, BLOCK))
        _argmax_sinc_kernel[grid](x2d, out, NROW, NCOL, ROWPITCH, 3.141592653589793115997963468544185161590576171875, BLOCK)
        return out
