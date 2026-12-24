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
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    total = N * D2 * W * H
    mask = offs < total

    l = offs % H
    tmp = offs // H
    k = tmp % W
    tmp2 = tmp // W
    j = tmp2 % D2
    i = tmp2 // D2

    # rot90 k=1 over dims (1,2): out[i,j,k,l] = in[i, k, W-1-j, l]
    src = (((i * D2 + k) * W + (W - 1 - j)) * H + l)

    x = tl.load(x_ptr + src, mask=mask)
    res = (x > threshold).to(tl.int8)
    tl.store(y_ptr + offs, res, mask=mask)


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
