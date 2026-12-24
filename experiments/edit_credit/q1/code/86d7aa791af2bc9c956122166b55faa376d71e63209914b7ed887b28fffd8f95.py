import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_kernel(
    X, Y,
    C, H, W,
    H_out, W_out,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    n_out = H_out * W_out

    row0 = pid // n_out
    col0 = pid % n_out
    h = col0 // W_out
    w = col0 % W_out

    base = row0 * C * H * W
    in_h = h * 2
    in_w = w * 2

    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < C

    stride = H * W
    c_off = offs * stride

    ptr00 = X + base + c_off + in_h * W + in_w
    ptr01 = X + base + c_off + in_h * W + (in_w + 1)
    ptr10 = X + base + c_off + (in_h + 1) * W + in_w
    ptr11 = X + base + c_off + (in_h + 1) * W + (in_w + 1)

    v00 = tl.load(ptr00, mask=mask, other=float("-inf"))
    v01 = tl.load(ptr01, mask=mask, other=float("-inf"))
    v10 = tl.load(ptr10, mask=mask, other=float("-inf"))
    v11 = tl.load(ptr11, mask=mask, other=float("-inf"))

    m = tl.maximum(tl.maximum(v00, v01), tl.maximum(v10, v11))

    out_stride = H_out * W_out
    out_c = offs * out_stride
    out_idx = out_c + h * W_out + w
    tl.store(Y + base + out_idx, m, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        H_out = H // 2
        W_out = W // 2
        out = torch.empty((N, C, H_out, W_out), device=x.device, dtype=x.dtype)

        total = N * C * H_out * W_out
        if total == 0:
            return out

        BLOCK_SIZE = triton.next_power_of_2(max(1, C))
        _maxpool2d_kernel[(total,)](
            x, out, C, H, W, H_out, W_out,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
