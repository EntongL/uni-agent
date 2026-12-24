import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mask_and_count_kernel(
    x_ptr,
    result_ptr,
    count_ptr,
    n_elements,
    zero_threshold,
    BLOCK: tl.constexpr,
):
    # Single fused kernel: every program writes its slice of the boolean mask
    #  (x > thr) | (x < -thr)  and atomically adds its slice's nonzero count
    # (x != 0) into a shared counter. count_ptr is pre-zeroed by the caller.
    pid = tl.program_id(0)
    npg = tl.num_programs(0)

    local_nonzero = tl.zeros((BLOCK,), dtype=tl.int32)
    for start in range(pid * BLOCK, n_elements, npg * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)

        logical = (x > zero_threshold) | (x < -zero_threshold)
        tl.store(result_ptr + offs, logical, mask=mask)

        local_nonzero += (x != 0).to(tl.int32)

    tl.atomic_add(count_ptr, tl.sum(local_nonzero, axis=0))


class ModelNew(nn.Module):
    def __init__(self, input_tensor_shape, zero_threshold):
        super().__init__()
        self.input_tensor_shape = input_tensor_shape
        self.zero_threshold = zero_threshold

    def forward(self, x):
        n_elements = x.numel()
        device = x.device

        result = torch.empty(x.shape, dtype=torch.bool, device=device)
        count = torch.zeros((), dtype=torch.int32, device=device)

        # fixed grid of 256 programs, loop tiles with tl.num_programs(0)
        grid = (256,)
        _mask_and_count_kernel[grid](
            x,
            result,
            count,
            n_elements,
            self.zero_threshold,
            BLOCK=1024,
        )

        return count, result
