import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _stack_tanh_kernel(
    x0, x1, x2, out,
    n, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    for off in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n
        v0 = tl.load(x0 + idx, mask=mask)
        v1 = tl.load(x1 + idx, mask=mask)
        v2 = tl.load(x2 + idx, mask=mask)
        t0 = tl.math.tanh(v0)
        t1 = tl.math.tanh(v1)
        t2 = tl.math.tanh(v2)
        # out has shape [3, n]; stack dim=0
        tl.store(out + 0 * n + idx, t0, mask=mask)
        tl.store(out + 1 * n + idx, t1, mask=mask)
        tl.store(out + 2 * n + idx, t2, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        self.tanh = nn.Tanh()

    def forward(self, *inputs):
        x0 = inputs[0]
        n = x0.numel()
        out = torch.empty((len(inputs), n), dtype=x0.dtype, device=x0.device)
        BLOCK = 1024
        grid = (256,)
        _stack_tanh_kernel[grid](
            x0, inputs[1], inputs[2], out, n,
            BLOCK=BLOCK,
        )
        return out
