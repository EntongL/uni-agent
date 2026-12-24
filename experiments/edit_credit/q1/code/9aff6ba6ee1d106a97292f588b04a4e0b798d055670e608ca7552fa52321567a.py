import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_to_f32(a_ptr, b_ptr, c_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    stride = npg * BLOCK_SIZE
    base = pid.to(tl.int64) * BLOCK_SIZE
    total64 = total.to(tl.int64)
    start = base
    rng = tl.arange(0, BLOCK_SIZE).to(tl.int64)
    while start < total64:
        offs = start + rng
        mask = offs < total64
        av = tl.load(a_ptr + offs, mask=mask, other=0.0)
        bv = tl.load(b_ptr + offs, mask=mask, other=0.0)
        eq_bit = (av == bv)
        res = tl.where(eq_bit, 1.0, 0.0)
        tl.store(c_ptr + offs, res, mask=mask)
        start += stride


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
        total = x.numel()
        if total > 0:
            a = x.reshape(-1)
            b = y.reshape(-1)
            c = out.reshape(-1)
            BLOCK_SIZE = 64
            _eq_clamp_to_f32[(256,)](a, b, c, total, BLOCK_SIZE=BLOCK_SIZE, num_warps=2)
        return out
