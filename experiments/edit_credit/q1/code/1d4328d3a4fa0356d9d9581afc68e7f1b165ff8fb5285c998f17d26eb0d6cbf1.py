import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(
    x_ptr, out_ptr, numel, zero_threshold, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        res = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _count_nonzero_kernel(
    x_ptr, out_ptr, numel, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in range(pid * BLOCK, numel, num_progs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask)
        count = tl.sum((x != 0).to(tl.int32))
        tl.atomic_add(out_ptr, count)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        numel = x.numel()
        device = x.device
        BLOCK = 256
        result = torch.empty_like(x, dtype=torch.bool)
        nonzero_count = torch.zeros(1, dtype=torch.int32, device=device)

        _logical_or_kernel[(256,)](
            x, result, numel, self.zero_threshold, BLOCK=BLOCK
        )
        _count_nonzero_kernel[(256,)](
            x, nonzero_count, numel, BLOCK=BLOCK
        )

        nonzero_count = nonzero_count.to(torch.int64)
        return nonzero_count, result
