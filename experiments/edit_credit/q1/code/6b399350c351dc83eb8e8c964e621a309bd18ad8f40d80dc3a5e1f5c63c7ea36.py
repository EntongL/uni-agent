import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_f32_kernel(a_ptr, b_ptr, c_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < total
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    eq_bit = (a == b)
    val = tl.where(eq_bit, 1.0, 0.0).to(tl.float32)
    val = tl.minimum(tl.maximum(val, 0.0), 1.0)
    tl.store(c_ptr + offs, val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        xa = x.contiguous()
        ya = y.contiguous()
        total = xa.numel()
        out_full = torch.empty(xa.shape, dtype=torch.float32, device=xa.device)
        if total == 0:
            return out_full
        af = xa.reshape(-1)
        bf = ya.reshape(-1)
        cf = out_full.reshape(-1)
        BS_host = _select_block(total)
        grid = ((total + BS_host - 1) // BS_host,)
        _eq_clamp_f32_kernel[grid](af, bf, cf, total, BLOCK_SIZE=BS_host)
        return out_full


def _select_block(total):
    import math
    target = 1024
    if total <= target:
        return max(1, 1 << int(math.ceil(math.log2(max(1, total)))))
    return target
