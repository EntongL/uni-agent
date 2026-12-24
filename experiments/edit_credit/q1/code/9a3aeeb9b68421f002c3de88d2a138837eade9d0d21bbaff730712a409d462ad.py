import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, threshold, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        res = (x > threshold) | (x < -threshold)
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _count_nonzero_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = tl.zeros((), dtype=tl.int64)
    for start in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        total += tl.sum((x != 0).to(tl.int64))
    tl.atomic_add(out_ptr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        threshold = self.zero_threshold

        result = torch.empty_like(x, dtype=torch.bool)
        count = torch.zeros((), dtype=torch.int64, device=x.device)

        BLOCK = 1024
        grid = (256,)
        _logical_or_kernel[grid](x, result, threshold, n_elements, BLOCK=BLOCK)
        _count_nonzero_kernel[grid](x, count, n_elements, BLOCK=BLOCK)

        return count, result
