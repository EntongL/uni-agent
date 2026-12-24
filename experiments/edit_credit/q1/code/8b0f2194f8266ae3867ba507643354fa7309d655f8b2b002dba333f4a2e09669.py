import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _avgpool1d_reduce_f32_kernel(
    x_ptr,          # input (B, C, W) contiguous, element dtype may be fp16/bf16/fp32
    out_ptr,        # output (B, C, 1, 1), same element dtype as x
    W,              # width (full reduction length)
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0)              # one program per (b, c) row, row in [0, B*C)
    base = row.to(tl.int64) * W
    offs = tl.arange(0, BLOCK_W)
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for start in tl.range(0, W, BLOCK_W):
        cur = start + offs
        blk = tl.load(x_ptr + base + cur, mask=(cur < W), other=0.0)
        acc += blk.to(tl.float32)
    total = tl.sum(acc, axis=0)
    mean = total / W.to(tl.float32)
    out_ptr[row] = mean.to(out_ptr.dtype.element_ty)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, W = x.shape
        x = x.contiguous()
        out = torch.empty((B, C, 1, 1), device=x.device, dtype=x.dtype)
        rows = B * C
        BLOCK_W = min(triton.next_power_of_2(W), 1024)
        _avgpool1d_reduce_f32_kernel[(rows,)](x, out, W, BLOCK_W=BLOCK_W)
        return out
