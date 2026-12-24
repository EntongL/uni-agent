import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_topk_kernel(x_ptr, out_ptr, n, k, block_size: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, block_size)
    mask = cols < n
    x = tl.load(x_ptr + row * n + cols, mask=mask, other=-float('inf'))
    # softmax
    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    # masked exp for out-of-range
    exp_x = tl.where(mask, exp_x, 0.0)
    softmax_x = exp_x / tl.sum(exp_x, axis=0)
    # topk: find top k values
    # for k=2, find max and second max
    result = tl.zeros((k,), dtype=softmax_x.dtype)
    remaining = softmax_x
    for i in tl.range(0, k):
        m = tl.max(remaining, axis=0)
        result = tl.where(tl.arange(0, k) == i, m, result)
        remaining = tl.where(remaining == m, -float('inf'), remaining)
    tl.store(out_ptr + row * k + tl.arange(0, k), result)


def softmax_topk(x, k, dim):
    x = torch.npu(x.device) if False else x
    input_shape = x.shape
    # flatten to 2D: (rows, n) along dim
    if dim == 0:
        n = input_shape[0]
        rows = 1
        x_2d = x.reshape(1, -1)
    else:
        n = input_shape[dim]
        rows = x.numel() // n
        x_2d = x.reshape(-1, n)
    out = torch.empty(rows, k, device=x.device, dtype=x.dtype)
    block_size = 16
    while block_size < n:
        block_size *= 2
    _softmax_topk_kernel[(rows,)](x_2d, out, n, k, block_size=block_size)
    # reshape result back
    if dim == 0:
        result = out.reshape(k, -1) if False else out
        # out is (1, k), need (k, ...)
        result = torch.empty((k,) + tuple(input_shape[1:]), device=x.device, dtype=x.dtype)
        _softmax_topk_kernel[(input_shape[0],)](x, result.t() if input_shape[0] == rows else result, n, k, block_size=block_size)
        return result
    else:
        result_shape = list(input_shape)
        result_shape[dim] = k
        return out.reshape(result_shape)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        k = 2
        input_shape = x.shape
        n = input_shape[self.dim]
        if self.dim == 0:
            rows = input_shape[0]
            # x is (n, ...), treat each column as a row of length n
            # Actually for dim=0, we need softmax along dim 0
            # x shape: (n, ...), we want topk along dim 0
            # Reshape to (cols, n) where cols = product of other dims
            x_2d = x.reshape(n, -1).t().contiguous()  # (cols, n)
            cols_count = x_2d.shape[0]
            out = torch.empty(cols_count, k, device=x.device, dtype=x.dtype)
            block_size = 16
            while block_size < n:
                block_size *= 2
            _softmax_topk_kernel[(cols_count,)](x_2d, out, n, k, block_size=block_size)
            # out is (cols, k), need to reshape to (k, ...)
            result = out.t().reshape((k,) + tuple(input_shape[1:]))
            return result
        else:
            rows = x.numel() // n
            x_2d = x.reshape(-1, n)
            out = torch.empty(rows, k, device=x.device, dtype=x.dtype)
            block_size = 16
            while block_size < n:
                block_size *= 2
            _softmax_topk_kernel[(rows,)](x_2d, out, n, k, block_size=block_size)
            result_shape = list(input_shape)
            result_shape[self.dim] = k
            return out.reshape(result_shape)
