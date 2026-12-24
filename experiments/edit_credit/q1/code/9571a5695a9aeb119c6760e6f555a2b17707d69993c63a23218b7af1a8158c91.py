import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    X, Y,
    c, h, w,
    h2, w2,
):
    pid = tl.program_id(0)

    # Decompose linear index into (n, c, h2i, w2j)
    w2j = pid % w2
    tmp = pid // w2
    h2i = tmp % h2
    tmp = tmp // h2
    c_i = tmp % c
    n_i = tmp // c

    # base pointer for this (n, c) channel at row 2*h2i, col 2*w2j
    base = X + ((n_i * c + c_i) * h + 2 * h2i) * w + 2 * w2j

    # 2x2 block offsets
    r0 = tl.arange(0, 2)
    c0 = tl.arange(0, 2)
    offsets = r0[:, None] * w + c0[None, :]
    mask = (r0[:, None] < 2) & (c0[None, :] < 2)

    block = tl.load(base + offsets, mask=mask, other=float("-inf"))
    val = tl.max(block)

    out_ptr = Y + ((n_i * c + c_i) * h2 + h2i) * w2 + w2j
    tl.store(out_ptr, val)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        n, c, h, w = x.shape
        h2 = h // 2
        w2 = w // 2
        y = torch.empty((n, c, h2, w2), device=x.device, dtype=x.dtype)

        total = n * c * h2 * w2
        if total == 0:
            return y

        grid = (total,)
        _maxpool2d_kernel[grid](x, y, c, h, w, h2, w2)
        return y
