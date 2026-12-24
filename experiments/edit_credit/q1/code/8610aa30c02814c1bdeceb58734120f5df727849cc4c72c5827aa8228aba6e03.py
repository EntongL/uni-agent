import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _count_nonzero_kernel(x_ptr, partial_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    acc = 0
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        acc += tl.sum(tl.where(x != 0, 1, 0).to(tl.int32))
    tl.store(partial_ptr + pid, acc)


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, n_elements, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, num_progs * BLOCK):
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        y = tl.logical_or(x > threshold, x < -threshold)
        tl.store(out_ptr + idx, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super().__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        n_elements = x.numel()
        grid = (256,)
        BLOCK = 1024

        partial = torch.empty(256, device=x.device, dtype=torch.int32)
        _count_nonzero_kernel[grid](x, partial, n_elements, BLOCK=BLOCK)
        nonzero_count = partial.sum().to(torch.int64)

        result = torch.empty_like(x, dtype=torch.bool)
        _logical_or_kernel[grid](x, result, n_elements, self.zero_threshold, BLOCK=BLOCK)

        return nonzero_count, result
