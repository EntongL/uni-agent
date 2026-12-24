import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_linear_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_classes, IN_DIM,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    c_start = cols * BLOCK_M

    # load full x row, compute softmax once
    offs_k = tl.arange(0, IN_DIM)
    xfull = tl.load(x_ptr + row * IN_DIM + offs_k)
    xfull = xfull - tl.max(xfull, 0)
    expv = tl.exp(xfull)
    denom = tl.sum(expv, 0)
    sfull = expv / denom
    sfull = tl.maximum(sfull, 0.0)

    offs_c = c_start + tl.arange(0, BLOCK_M)
    mask_c = offs_c < num_classes
    # weight is [num_classes, IN_DIM], load [BLOCK_M, IN_DIM]
    wk = tl.load(weight_ptr + offs_c[:, None] * IN_DIM + offs_k[None, :], mask=mask_c[:, None], other=0.0)
    acc = tl.sum(wk * sfull[None, :], 1)
    bias = tl.load(bias_ptr + offs_c, mask=mask_c, other=0.0)
    acc += bias
    tl.store(out_ptr + row * num_classes + offs_c, acc, mask=mask_c)


class ModelNew(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.fc = nn.Linear(1024, num_classes)
        self.num_classes = num_classes
        self.IN_DIM = 1024

    def forward(self, x):
        out = torch.empty((x.shape[0], self.num_classes), device=x.device, dtype=x.dtype)
        BLOCK_M = 128
        grid = (x.shape[0], (self.num_classes + BLOCK_M - 1) // BLOCK_M)
        _softmax_linear_kernel[grid](x, self.fc.weight, self.fc.bias, out, self.num_classes, self.IN_DIM, BLOCK_M)
        return out
