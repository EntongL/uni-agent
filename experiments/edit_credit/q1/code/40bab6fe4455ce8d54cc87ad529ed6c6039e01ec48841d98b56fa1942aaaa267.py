import torch
import triton
import triton.language as tl


@triton.jit
def _div_isnan_kernel(x_ptr, out_ptr, dv, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for start in tl.range(pid * BLOCK_SIZE, N, nprog * BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        mask = offs < N
        x = tl.load(x_ptr + offs, mask=mask)
        r = x / dv
        rnan = (r != r)
        tl.store(out_ptr + offs, rnan, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, div_value):
        super().__init__()
        self.div_value = div_value

    def forward(self, x):
        N = x.numel()
        x_flat = x.reshape(-1)
        out = torch.empty(N, dtype=torch.bool, device=x.device)
        dv = float(self.div_value)
        BLOCK_SIZE = 128
        _div_isnan_kernel[(256,)](x_flat, out, dv, N, BLOCK_SIZE=BLOCK_SIZE)
        return out.reshape(x.shape)
