import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _ge_log_softmax_kernel(x_ptr, out_ptr, threshold, N, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=mask, other=float('-inf'))
    ge = (x >= threshold).to(tl.float32)
    # masked-out lanes must not affect max/sum
    ge = tl.where(mask, ge, float('-inf'))
    m = tl.max(ge, axis=0)
    exp = tl.exp(ge - m)
    exp = tl.where(mask, exp, 0.0)
    denom = tl.sum(exp, axis=0)
    result = tl.log(exp / denom)
    tl.store(out_ptr + row * N + cols, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.threshold = threshold

    def forward(self, x, y):
        x = x.contiguous()
        out = torch.empty_like(x, dtype=torch.float32)
        N = x.shape[1]
        BLOCK_N = triton.next_power_of_2(N)
        _ge_log_softmax_kernel[(x.shape[0],)](
            x, out, self.threshold, N, BLOCK_N=BLOCK_N
        )
        return out
