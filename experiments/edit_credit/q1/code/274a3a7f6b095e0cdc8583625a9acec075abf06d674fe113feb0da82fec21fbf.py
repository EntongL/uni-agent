import torch
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    x1_ptr, x2_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr,
):
    # Single launch. pid0 selects the slice (0 -> x1, 1 -> x2); the
    # remaining programs loop over tiles of that slice with num_programs.
    pid = tl.program_id(0)
    slice_id = pid % 2
    src = tl.where(slice_id == 0, x1_ptr, x2_ptr)
    dst = dst_ptr + slice_id * n_elements
    sub = pid // 2
    num = tl.num_programs(0) // 2
    for start in range(sub * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        val = tl.load(src + offs, mask=mask)
        tl.store(dst + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        out = torch.empty((2, x1.shape[0], x1.shape[1], x1.shape[2], x1.shape[3]),
                          device=x1.device, dtype=x1.dtype)
        n = x1.numel()
        BLOCK = 1024
        grid = (512,)
        _stack_kernel[grid](x1, x2, out, n, BLOCK=BLOCK, num_warps=4)
        return out
