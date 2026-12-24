import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prod_xor_kernel(x_ptr, other_ptr, out_ptr, N, BLOCK: tl.constexpr):
    # x shape: (batch, 3, 64, 64) -> prod over dim=1 (the 3)
    # result shape: (batch, 1, 64, 64), then xor with other (1,64,64)
    batch = tl.num_programs(0)
    pid = tl.program_id(0)
    # each program handles one batch element's 64x64 = 4096 elements
    # loop over tiles of the 4096 elements
    flat_size = 4096  # 64*64
    for off in range(0, flat_size, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        # load x[batch, 0, idx], x[batch, 1, idx], x[batch, 2, idx]
        # x is (batch, 3, 64, 64), so x[b, c, i] is at b*3*4096 + c*4096 + i
        base = pid * 3 * flat_size
        x0 = tl.load(x_ptr + base + 0 * flat_size + idx)
        x1 = tl.load(x_ptr + base + 1 * flat_size + idx)
        x2 = tl.load(x_ptr + base + 2 * flat_size + idx)
        prod_val = x0 * x1 * x2
        # xor with other
        other_val = tl.load(other_ptr + idx)
        result = tl.bitwise_xor(prod_val.to(tl.int64), other_val.to(tl.int64)).to(tl.float32)
        # store to out[batch, 0, idx]
        tl.store(out_ptr + pid * flat_size + idx, result)


class ModelNew(nn.Module):
    def __init__(self, input_shape, other_shape):
        super().__init__()
        self.other = nn.Parameter(torch.randn(other_shape))

    def forward(self, x):
        out = torch.empty((x.shape[0], 1, 64, 64), device=x.device, dtype=torch.float32)
        _prod_xor_kernel[(x.shape[0],)](x, self.other, out, 64 * 64, BLOCK=4096)
        return out
