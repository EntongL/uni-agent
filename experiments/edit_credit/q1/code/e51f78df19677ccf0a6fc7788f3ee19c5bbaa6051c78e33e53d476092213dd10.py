import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(X, Out, N, Threshold, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + offs)
    m = tl.max(x, axis=0)
    e = tl.exp(x - m)
    s = e / tl.sum(e, axis=0)
    thr = tl.full([1], 1.0, dtype=tl.float32) * Threshold
    res = (s < thr).to(tl.int8)
    tl.store(Out + row * N + offs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = float(threshold)

    def forward(self, x):
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n = x.shape[1]
        block = triton.next_power_of_2(n)
        _softmax_lt_kernel[(x.shape[0],)](
            x, out, n, self.threshold, BLOCK=block
        )
        return out
