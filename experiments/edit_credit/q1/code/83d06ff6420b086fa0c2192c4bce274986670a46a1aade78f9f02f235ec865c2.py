import torch
import triton
import triton.language as tl


@triton.jit
def _mask_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # Loop over tiles across the whole flattened tensor using num_programs.
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = (x != 0)
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _threshold_kernel(x_ptr, out_ptr, n, threshold, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        res = (x > threshold) | (x < -threshold)
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _count_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    total = 0
    for start in range(pid * BLOCK, n, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        total += tl.sum((x != 0).to(tl.int32), axis=0)
    tl.store(out_ptr + pid, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n = x.numel()
        BLOCK = 1024
        grid = 256

        out_mask = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _mask_kernel[grid](x, out_mask, n, BLOCK=BLOCK)

        out_thr = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        _threshold_kernel[grid](x, out_thr, n, self.zero_threshold, BLOCK=BLOCK)

        partial = torch.empty(grid, dtype=torch.int32, device=x.device)
        _count_kernel[grid](x, partial, n, BLOCK=BLOCK)
        nonzero_count = partial.sum()

        return nonzero_count, out_thr
