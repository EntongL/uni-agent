import torch
import triton
import triton.language as tl


@triton.jit
def _grid_relu_kernel(Yp, Op, H, W, BLOCK_SIZE: tl.constexpr):
    # Each element index maps to (n, c, i, j) in row-major (N, C, H, W) layout.
    # Reference computes out = relu(y + grid_y) where grid_y = j (spatial col).
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = tl.num_programs(0) * BLOCK_SIZE
    mask = offs < total

    Wf = W.to(tl.int64)
    j = offs % Wf
    i = (offs // Wf) % H
    c = (offs // (Wf * H)) % 3
    n = offs // (Wf * H * 3)
    base = n * (3 * H * Wf) + c * (H * Wf) + i * Wf + j

    y = tl.load(Yp + base, mask=mask, other=0.0)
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
        _grid_relu_kernel[grid](y, out, H, W, BLOCK_SIZE=BLOCK_SIZE)
        return out
