import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(x_ptr, out_ptr, n_elements, zero_threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        result = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(out_ptr + offs, result, mask=mask)


@triton.jit
def _count_nonzero_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    # Each program accumulates its own partial count and atomically adds it
    # into the single output slot, so the full reduction happens in-kernel.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 0
    for offset in range(pid * BLOCK, n_elements, nprog * BLOCK):
        offs = offset + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        total += tl.sum((x != 0).to(tl.int32))
    tl.atomic_add(out_ptr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        result = torch.empty_like(x, dtype=torch.bool)
        nonzero_count = torch.zeros(1, dtype=torch.int32, device=x.device)
        BLOCK = 1024
        grid = (256,)
        _logical_or_kernel[grid](
            x, result, n_elements, self.zero_threshold, BLOCK=BLOCK,
        )
        _count_nonzero_kernel[grid](
            x, nonzero_count, n_elements, BLOCK=BLOCK,
        )
        nonzero_count = nonzero_count[0].to(torch.int64)
        return nonzero_count, result
