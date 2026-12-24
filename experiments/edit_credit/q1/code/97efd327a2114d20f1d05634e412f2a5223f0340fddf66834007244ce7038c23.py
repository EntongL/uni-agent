import torch
import triton
import triton.language as tl


@triton.jit
def _log_isnan_kernel(X, OUT, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(X + offsets, mask=mask)
    lx = tl.log(x)
    is_nan = tl.math.isnan(lx)
    tl.store(OUT + offsets, is_nan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        self.input_channels = input_channels

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty(x.shape, dtype=torch.bool, device=x.device)
        n_elements = x.numel()
        BLOCK_SIZE = 1024
        # number of programs to cover all elements
        nprog = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
        if nprog < 1:
            nprog = 1
        _log_isnan_kernel[(nprog,)](x, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out
