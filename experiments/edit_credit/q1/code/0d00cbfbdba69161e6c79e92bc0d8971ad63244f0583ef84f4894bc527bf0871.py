import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _probe_kernel(Xp, Cp, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    val = tl.load(Xp + offs)
    r = tl.bitwise_xor(val, val)
    tl.store(Cp + offs, r)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        return x


if __name__ == "__main__":
    print("probe")
