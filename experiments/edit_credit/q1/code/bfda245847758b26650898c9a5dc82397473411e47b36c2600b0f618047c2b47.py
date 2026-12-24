import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _lt_kernel(X, Out, N, threshold, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    x = tl.load(X + row * N + offs)
    res = (x < threshold).to(tl.uint8)
    tl.store(Out + row * N + offs, res)


class ModelNew(nn.Module):
    def __init__(self, input_size, threshold):
        super().__init__()
        self.input_size = input_size
        self.threshold = threshold

    def forward(self, x):
        p = torch.softmax(x, dim=1)
        buf = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
        n = x.shape[1]
        block_n = triton.next_power_of_2(n)
        _lt_kernel[(x.shape[0],)](
            p, buf, n, float(self.threshold), BLOCK_N=block_n
        )
        return buf.view(torch.bool)
