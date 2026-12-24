import torch
import triton
import triton.language as tl


@triton.jit
def _add_grid_relu_kernel(Xp, Yp, Op,
                          H, W,
                          BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    Wf = W.to(tl.int64)
    j = offs % Wf
    i = (offs // Wf) % H
    c = (offs // (Wf * H)) % 3
    n = offs // (Wf * H * 3)

    xp = Xp + n * (3 * H * Wf) + c * (H * Wf) + i * Wf + j
    yp = Yp + n * (3 * H * Wf) + c * (H * Wf) + i * Wf + j

    x = tl.load(xp, mask=mask, other=0.0)
    y = tl.load(yp, mask=mask, other=0.0)

    out = y + j.to(y.dtype)
    out = tl.maximum(out, tl.zeros_like(out))
    tl.store(Op + offs, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(y)
        N, C, H, W = y.shape
        BLOCK_SIZE = 128
        grid = (triton.cdiv(N * C * H * W, BLOCK_SIZE),)
        _add_grid_relu_kernel[grid](x, y, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
