import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _softmax_lt_kernel(E, Out, N, threshold, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    e = tl.load(E + row * N + offs).to(tl.float32)
    denom = tl.sum(e, axis=0)
    p = e / denom
    res = (p < threshold).to(tl.uint8)
    tl.store(Out + row * N + offs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        x_max = x.max(dim=1, keepdim=True).values
        e = torch.exp(x - x_max)
        buf = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
        n = x.shape[1]
        block_n = triton.next_power_of_2(n)
        _softmax_lt_kernel[(x.shape[0],)](
            e, buf, n, float(self.threshold), BLOCK_N=block_n
        )
        return buf.view(torch.bool)
