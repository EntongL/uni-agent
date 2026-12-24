import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(X, Out, N_ELEMENTS, CLIP, in_stride0, in_stride1, out_s0, out_s1, out_s2, ROWS, COLS, SDIM, BLOCK: tl.constexpr):
    # Each program handles a chunk of the output tensor.
    # Output is 3 * ROWS * COLS elements total.
    # We linearize the output and each program processes BLOCK elements.
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    total = 3 * ROWS * COLS
    chunk = tl.cdiv(total, nprog)
    start = pid * chunk
    end = tl.minimum(start + chunk, total)

    for idx in range(start, end, BLOCK):
        offs = idx + tl.arange(0, BLOCK)
        mask = offs < end
        # linear index in output -> (copy, row, col)
        if SDIM == 0:
            # output shape (3, ROWS, COLS)
            copy = offs // (ROWS * COLS)
            rem = offs % (ROWS * COLS)
            row = rem // COLS
            col = rem % COLS
            in_idx = row * in_stride0 + col * in_stride1
        else:
            # output shape (ROWS, 3, COLS)
            row = offs // (3 * COLS)
            rem = offs % (3 * COLS)
            copy = rem // COLS
            col = rem % COLS
            in_idx = row * in_stride0 + col * in_stride1
        vals = tl.load(X + in_idx, mask=mask, other=0.0)
        vals = tl.minimum(tl.maximum(vals, -CLIP), CLIP)
        tl.store(Out + offs, vals, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        rows, cols = x.shape
        out_shape = list(x.shape)
        out_shape.insert(self.stack_dimension, 3)
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        BLOCK = 128
        grid = (256,)
        _clip_stack_kernel[grid](
            x, out, rows * cols, self.clip_value,
            cols, 1,
            out_shape[1] * out_shape[2], out_shape[2], 1,
            rows, cols, self.stack_dimension,
            BLOCK=BLOCK,
        )
        return out
