import torch
import triton
import triton.language as tl


@triton.jit
def _stack_kernel(
    x1_ptr, x2_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr,
):
    # Single launch. pid0 < num//2 copies x1 into out[0]; the rest copy x2
    # into out[1]. Each half loops over tiles with num_programs.
    pid = tl.program_id(0)
    num = tl.num_programs(0)
    half = num // 2
    offs = tl.arange(0, BLOCK)
    if pid < half:
        for start in range(pid * BLOCK, n_elements, half * BLOCK):
            mask = (start + offs) < n_elements
            val = tl.load(x1_ptr + start + offs, mask=mask)
            tl.store(dst_ptr + start + offs, val, mask=mask)
    else:
        for start in range((pid - half) * BLOCK, n_elements, half * BLOCK):
            mask = (start + offs) < n_elements
            val = tl.load(x2_ptr + start + offs, mask=mask)
            tl.store(dst_ptr + n_elements + start + offs, val, mask=mask)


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
