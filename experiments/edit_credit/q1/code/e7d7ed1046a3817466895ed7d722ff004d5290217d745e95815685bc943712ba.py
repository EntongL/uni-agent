import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_rot90_kernel(
    x_ptr,
    y_ptr,
    threshold,
    N, D2, W, H,
    BLOCK_SIZE: tl.constexpr,
):
    """gt-then-rot90(dims=(1,2), k=1); one output element per program, 1D grid.

    out[i, j, k, l] = (x[i, k, W-1-j, l] > threshold)
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * D2 * W * H
    mask = offs < total

    l = offs % H
    t1 = offs // H
    k = t1 % W
    t2 = t1 // W
    j = t2 % D2
    i = t2 // D2

    # source index for rot90(k=1, dims=(1,2)): out[i,j,k,l] reads x[i,k,W-1-j,l]
    src = (((i * D2 + k) * W + (W - 1 - j)) * H + l)

    val = tl.load(x_ptr + src, mask=mask)
    out = val > threshold
    tl.store(y_ptr + offs, out, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, tensor_shape):
        super().__init__()
        self.tensor = nn.Parameter(torch.randn(*tensor_shape))

    def forward(self, threshold=0.0):
        x = self.tensor
        N, D2, W, H = x.shape
        y = torch.empty(N, D2, W, H, dtype=torch.bool, device=x.device)
        total = N * D2 * W * H
        BLOCK_SIZE = 128
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _gt_rot90_kernel[grid](x, y, threshold, N, D2, W, H, BLOCK_SIZE=BLOCK_SIZE)
        return y
