import torch
import triton
import triton.language as tl


@triton.jit
def _eq_clamp_f32_one_tile(a_ptr, b_ptr, c_ptr, total, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < total.to(tl.int64)
    av = tl.load(a_ptr + offs, mask=mask, other=0.0)
    bv = tl.load(b_ptr + offs, mask=mask, other=0.0)
    eq_bit = (av == bv)
    val = tl.where(eq_bit, 1.0, 0.0).to(tl.float32)
    val = tl.minimum(tl.maximum(val, 0.0), 1.0)
    tl.store(c_ptr + offs, val, mask=mask)


@triton.jit
def _eq_clamp_f32_gridstride(a_ptr, b_ptr, c_ptr, total, nprog, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    step = (nprog.to(tl.int64)) * BLOCK_SIZE
    total64 = total.to(tl.int64)
    start = pid * BLOCK_SIZE
    off = start
    while off < total64:
        offs = off + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offs < total64
        av = tl.load(a_ptr + offs, mask=mask, other=0.0)
        bv = tl.load(b_ptr + offs, mask=mask, other=0.0)
        eq_bit = (av == bv)
        val = tl.where(eq_bit, 1.0, 0.0).to(tl.float32)
        val = tl.minimum(tl.maximum(val, 0.0), 1.0)
        tl.store(c_ptr + offs, val, mask=mask)
        off += step


class ModelNew(torch.nn.Module):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        shape_ref = x.shape
        dev = x.device
        total = x.numel()
        out = torch.empty(shape_ref, dtype=torch.float32, device=dev)
        if total == 0:
            return out
        xf = x.reshape(-1).contiguous()
        yf = y.reshape(-1).contiguous()
        of = out.reshape(-1)
        BS = 1024
        exact_tiles = (total + BS - 1) // BS
        if exact_tiles <= 65535:
            grid = (exact_tiles,)
            _eq_clamp_f32_one_tile[grid](xf, yf, of, total, BLOCK_SIZE=BS, num_warps=4)
        else:
            GP = 65535
            while (GP * BS) < total and GP > 1:
                GP = (GP + 1) // 2
            grid = (GP,)
            _eq_clamp_f32_gridstride[grid](xf, yf, of, total, GP, BLOCK_SIZE=BS, num_warps=4)
        return out
