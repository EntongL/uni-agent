import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_log_softmax_kernel(
    x0, x1, x2, x3, x4, x5, x6, x7, x8, x9,
    out,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1)

    v0 = tl.load(x0 + row * COLS + col)
    v1 = tl.load(x1 + row * COLS + col)
    v2 = tl.load(x2 + row * COLS + col)
    v3 = tl.load(x3 + row * COLS + col)
    v4 = tl.load(x4 + row * COLS + col)
    v5 = tl.load(x5 + row * COLS + col)
    v6 = tl.load(x6 + row * COLS + col)
    v7 = tl.load(x7 + row * COLS + col)
    v8 = tl.load(x8 + row * COLS + col)
    v9 = tl.load(x9 + row * COLS + col)

    m = tl.maximum(tl.maximum(tl.maximum(tl.maximum(v0, v1), tl.maximum(v2, v3)),
                              tl.maximum(tl.maximum(v4, v5), tl.maximum(v6, v7))),
                   tl.maximum(v8, v9))

    e0 = tl.exp(v0 - m)
    e1 = tl.exp(v1 - m)
    e2 = tl.exp(v2 - m)
    e3 = tl.exp(v3 - m)
    e4 = tl.exp(v4 - m)
    e5 = tl.exp(v5 - m)
    e6 = tl.exp(v6 - m)
    e7 = tl.exp(v7 - m)
    e8 = tl.exp(v8 - m)
    e9 = tl.exp(v9 - m)

    log_sum = tl.log(e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7 + e8 + e9)

    base = row * COLS + col
    tl.store(out + 0 * ROWS * COLS + base, v0 - m - log_sum)
    tl.store(out + 1 * ROWS * COLS + base, v1 - m - log_sum)
    tl.store(out + 2 * ROWS * COLS + base, v2 - m - log_sum)
    tl.store(out + 3 * ROWS * COLS + base, v3 - m - log_sum)
    tl.store(out + 4 * ROWS * COLS + base, v4 - m - log_sum)
    tl.store(out + 5 * ROWS * COLS + base, v5 - m - log_sum)
    tl.store(out + 6 * ROWS * COLS + base, v6 - m - log_sum)
    tl.store(out + 7 * ROWS * COLS + base, v7 - m - log_sum)
    tl.store(out + 8 * ROWS * COLS + base, v8 - m - log_sum)
    tl.store(out + 9 * ROWS * COLS + base, v9 - m - log_sum)


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        n = len(x)
        rows, cols = x[0].shape
        # Move inputs to NPU if they are on CPU
        if x[0].device.type == 'cpu':
            dev = torch.device('npu', torch.npu.current_device())
            x = [t.npu(dev) for t in x]
        out = torch.empty((n, rows, cols), dtype=x[0].dtype, device=x[0].device)
        grid = (rows, cols)
        _stack_log_softmax_kernel[grid](
            x[0], x[1], x[2], x[3], x[4],
            x[5], x[6], x[7], x[8], x[9],
            out,
            ROWS=rows, COLS=cols,
        )
        return out
