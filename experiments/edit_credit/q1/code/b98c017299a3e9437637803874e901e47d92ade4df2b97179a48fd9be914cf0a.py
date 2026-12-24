import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(X, OUT, C, BLOCK_C: tl.constexpr):
    row = tl.program_id(0)
    x_ptr = X + row * C
    c = tl.arange(0, BLOCK_C)
    mask = c < C
    x = tl.load(x_ptr + c, mask=mask)
    m = tl.max(x, axis=0)
    y = tl.log2(m)
    tl.store(OUT + row, y)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        orig_shape = x.shape
        x2 = x.contiguous()
        C = x2.shape[-1]
        x2 = x2.view(-1, C)
        M = x2.shape[0]
        out = torch.empty((M, 1), device=x.device, dtype=x.dtype)
        BLOCK_C = triton.next_power_of_2(C)
        _max_log2_kernel[(M,)](x2, out, C, BLOCK_C=BLOCK_C)
        return out.view(orig_shape[0], 1, orig_shape[2], orig_shape[3])
