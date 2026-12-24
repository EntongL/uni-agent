import torch
import triton
import triton.language as tl


@triton.jit
def _median_ne_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(x_ptr + row * N + offs, mask=mask, other=float('inf'))
    # torch.median for dim with even size returns the lower middle element,
    # i.e. the element at 0-based index (N-1)//2 after sorting ascending.
    target_index = (N - 1) // 2
    result = vals
    for i in range(0, target_index + 1):
        m = tl.min(result)
        is_min = (result == m)
        min_idx = tl.min(tl.where(is_min, offs, BLOCK))
        result = tl.where(offs == min_idx, float('inf'), result)
    median_val = tl.min(result)
    out = (median_val != 0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        N, M = x.shape
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(M)
        _median_ne_kernel[(N,)](x, out, M, BLOCK=BLOCK)
        return out
