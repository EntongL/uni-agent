import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_linear_kernel(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    num_classes,
    IN_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.program_id(1)
    c_start = cols * BLOCK_M

    # compute softmax denominator from full row
    xfull_max = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for k in range(0, IN_DIM, BLOCK_K):
        xk = tl.load(x_ptr + row * IN_DIM + k + tl.arange(0, BLOCK_K))
        xfull_max = tl.maximum(xfull_max, tl.max(xk, 0))

    exp_sum = tl.zeros([1], dtype=x_ptr.dtype.element_ty)
    for k in range(0, IN_DIM, BLOCK_K):
        xk = tl.load(x_ptr + row * IN_DIM + k + tl.arange(0, BLOCK_K))
        exp_sum += tl.sum(tl.exp(xk - xfull_max), 0)

    denom = exp_sum
    sfull_row = tl.zeros([BLOCK_K], dtype=x_ptr.dtype.element_ty)

    offs_c = c_start + tl.arange(0, BLOCK_M)
    mask_c = offs_c < num_classes
    acc = tl.zeros([BLOCK_M], dtype=out_ptr.dtype.element_ty)
    for k in range(0, IN_DIM, BLOCK_K):
        xk = tl.load(x_ptr + row * IN_DIM + k + tl.arange(0, BLOCK_K))
        sk = tl.exp(xk - xfull_max) / denom
        sk = tl.maximum(sk, 0.0)
        wk = tl.load(weight_ptr + offs_c[:, None] * IN_DIM + k + tl.arange(0, BLOCK_K)[None, :], mask=mask_c[:, None], other=0.0)
        acc += tl.sum(wk * sk[None, :], 1)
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
        BLOCK_M = 64
        BLOCK_K = 64
        grid = (x.shape[0], (self.num_classes + BLOCK_M - 1) // BLOCK_M)
        _softmax_linear_kernel[grid](x, self.fc.weight, self.fc.bias, out, self.num_classes, IN_DIM=self.IN_DIM, BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K)
        return out
