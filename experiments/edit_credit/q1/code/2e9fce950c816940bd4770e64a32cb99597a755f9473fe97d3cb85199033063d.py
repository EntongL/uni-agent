import torch
import triton
import triton.language as tl


@triton.jit
def _rsqrt_remainder_kernel(X, Div, Out, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid, n_elements, num_programs * BLOCK_SIZE):
        offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(X + offsets, mask=mask)
        r = tl.rsqrt(x)
        d = tl.load(Div)
        out = r - d * tl.floor(r / d)
        tl.store(Out + offsets, out, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, input_size, divisor):
        super().__init__()
        self.divisor = divisor

    def forward(self, x):
        out = torch.empty_like(x)
        divisor_tensor = torch.tensor([float(self.divisor)], dtype=x.dtype, device=x.device)
        n = x.numel()
        BLOCK_SIZE = 256
        grid = (256,)
        _rsqrt_remainder_kernel[grid](x, divisor_tensor, out, n, BLOCK_SIZE=BLOCK_SIZE)
        return out
