import torch
import triton
import triton.language as tl


@triton.jit
def _maxpool2d_2x2_kernel(X, Out,
                          C, H, W,
                          BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    n = tl.num_programs(0)
    pid0 = tl.program_id(0)

    h_out = H // 2
    w_out = W // 2
    total = C * h_out * w_out

    base = pid0 * (BLOCK_H * BLOCK_W)
    offs_h = tl.arange(0, BLOCK_H)
    offs_w = tl.arange(0, BLOCK_W)

    for _ in range(0, (total - base + n * (BLOCK_H * BLOCK_W) - 1) // (n * (BLOCK_H * BLOCK_W))):
        idx = base + offs_h[:, None] * BLOCK_W + offs_w[None, :]
        idx = tl.reshape(idx, (BLOCK_H * BLOCK_W,))

        valid = idx < total
        co = tl.where(valid, idx, 0)
        c = co // (h_out * w_out)
        rem = co % (h_out * w_out)
        oh = rem // w_out
        ow = rem % w_out

        x00 = tl.load(X + c * H * W + (2 * oh) * W + (2 * ow), mask=valid)
        x01 = tl.load(X + c * H * W + (2 * oh) * W + (2 * ow + 1), mask=valid)
        x10 = tl.load(X + c * H * W + (2 * oh + 1) * W + (2 * ow), mask=valid)
        x11 = tl.load(X + c * H * W + (2 * oh + 1) * W + (2 * ow + 1), mask=valid)

        res = tl.maximum(tl.maximum(x00, x01), tl.maximum(x10, x11))
        tl.store(Out + co, res, mask=valid)

        base += n * (BLOCK_H * BLOCK_W)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape
        x = x.contiguous()
        out = torch.empty((N, C, H // 2, W // 2), dtype=x.dtype, device=x.device)
        total = C * (H // 2) * (W // 2)
        BLOCK = 32
        grid = (256,)
        _maxpool2d_2x2_kernel[grid](x, out, C, H, W, BLOCK_H=BLOCK, BLOCK_W=BLOCK)
        return out
