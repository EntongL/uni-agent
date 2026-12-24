import torch
import triton
import triton.language as tl


@triton.jit
def _stack_copy_kernel(
    src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr,
):
    # Fixed grid of 256 programs; each loops over tiles with num_programs.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        val = tl.load(src_ptr + offs, mask=mask)
        tl.store(dst_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x1, x2):
        out = torch.empty((2, x1.shape[0], x1.shape[1], x1.shape[2], x1.shape[3]),
                          device=x1.device, dtype=x1.dtype)
        n = x1.numel()
        BLOCK = 1024
        grid = (256,)
        _stack_copy_kernel[grid](x1, out[0], n, BLOCK=BLOCK, num_warps=4)
        _stack_copy_kernel[grid](x2, out[1], n, BLOCK=BLOCK, num_warps=4)
        return out
