import torch
import triton
import triton.language as tl


@triton.jit
def _std_kernel(x_ptr, out_ptr, input_size, height, width, block: tl.constexpr):
    # each program handles one batch element: compute std over dim=1
    b = tl.program_id(0)
    # total elements per batch along dim=1: input_size * height * width
    total = input_size * height * width
    # sum and sum of squares
    total_sum = tl.zeros((1,), dtype=tl.float32)
    total_sq = tl.zeros((1,), dtype=tl.float32)
    for off in range(0, total, block):
        idx = off + tl.arange(0, block)
        mask = idx < total
        vals = tl.load(x_ptr + b * total + idx, mask=mask, other=0.0)
        total_sum += tl.sum(vals)
        total_sq += tl.sum(vals * vals)
    mean = total_sum / total
    var = total_sq / total - mean * mean
    std = tl.sqrt(tl.maximum(var, 0))
    # store std for this batch (keepdim)
    tl.store(out_ptr + b, std)


@triton.jit
def _addcmul_kernel(x_ptr, std_ptr, out_ptr, input_size, height, width, block: tl.constexpr):
    # result = std_x * std_x + x  (value=1)
    # std_x is per-batch scalar (keepdim), so result[b,i,h,w] = std[b]^2 + x[b,i,h,w]
    b = tl.program_id(0)
    total = input_size * height * width
    std_val = tl.load(std_ptr + b)
    std_sq = std_val * std_val
    for off in range(0, total, block):
        idx = off + tl.arange(0, block)
        mask = idx < total
        vals = tl.load(x_ptr + b * total + idx, mask=mask, other=0.0)
        result = std_sq + vals
        tl.store(out_ptr + b * total + idx, result, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, reduction_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.reduction_size = reduction_size

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        input_size = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        std_x = torch.empty(batch_size, device=x.device, dtype=torch.float32)
        out = torch.empty_like(x)

        _std_kernel[(batch_size,)](x, std_x, input_size, height, width, block=4096)
        _addcmul_kernel[(batch_size,)](x, std_x, out, input_size, height, width, block=4096)
        return out
