import torch
import triton
import triton.language as tl


@triton.jit
def _logical_or_kernel(
    x_ptr,
    out_ptr,
    zero_threshold,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Fixed grid of programs; each loops over tiles with num_programs(0).
    pid = tl.program_id(0)
    nprogs = tl.num_programs(0)

    for start in range(pid * BLOCK, n_elements, nprogs * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        res = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(out_ptr + offs, res, mask=mask)


@triton.jit
def _count_nonzero_kernel(
    x_ptr,
    count_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Single program: loop over all elements and count nonzero.
    total = 0
    for start in range(0, n_elements, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        nz = tl.sum((x != 0).to(tl.int32))
        total += nz
    tl.store(count_ptr, total)


class ModelNew(torch.nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super(ModelNew, self).__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        x = x.contiguous()
        n_elements = x.numel()
        device = x.device

        # logical_or output
        result = torch.empty_like(x, dtype=torch.bool)
        BLOCK = 1024
        grid = (256,)
        _logical_or_kernel[grid](
            x,
            result,
            self.zero_threshold,
            n_elements,
            BLOCK=BLOCK,
        )

        # count_nonzero scalar
        count = torch.empty((), dtype=torch.int64, device=device)
        _count_nonzero_kernel[(1,)](
            x,
            count,
            n_elements,
            BLOCK=BLOCK,
        )

        return count, result
