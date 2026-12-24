import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _logsoftmax_tanh_kernel(x_ptr, out_ptr,
                            N, C, HW,
                            BLOCK_HW: tl.constexpr):
    # each program handles one (n, hw_chunk) and all C channels
    n = tl.program_id(0)
    hw_block_start = tl.program_id(1) * BLOCK_HW
    hw_offsets = hw_block_start + tl.arange(0, BLOCK_HW)
    hw_mask = hw_offsets < HW

    base = x_ptr + n * (C * HW)
    # load values across channels for numerical stability, find max over C
    # We'll process positions one lane-group of HW at a time.
    # For stability compute max over c of x[n,c,hw].
    m = tl.full((BLOCK_HW,), float("-inf"), tl.float32)
    for c in tl.range(0, C):
        vals = tl.load(base + c * HW + hw_offsets, mask=hw_mask)
        m = tl.maximum(m, vals)

    # sum of exp
    total = tl.zeros((BLOCK_HW,), tl.float32)
    for c in tl.range(0, C):
        vals = tl.load(base + c * HW + hw_offsets, mask=hw_mask)
        total += tl.exp(vals - m)

    log_sum = tl.log(total)
    out_base = out_ptr + n * (C * HW)
    for c in tl.range(0, C):
        vals = tl.load(base + c * HW + hw_offsets, mask=hw_mask)
        log_softmax_val = vals - m - log_sum
        y = tl.math.tanh(log_softmax_val)
        tl.store(out_base + c * HW + hw_offsets, y, mask=hw_mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

    def forward(self, x):
        N, C, H, W = x.shape
        HW = H * W
        x2 = x.reshape(N, C, HW)
        out = torch.empty_like(x2)
        BLOCK_HW = 64
        grid = (N, triton.cdiv(HW, BLOCK_HW))
        _logsoftmax_tanh_kernel[grid](x2, out, N, C, HW, BLOCK_HW=BLOCK_HW)
        return out.reshape(N, C, H, W)
