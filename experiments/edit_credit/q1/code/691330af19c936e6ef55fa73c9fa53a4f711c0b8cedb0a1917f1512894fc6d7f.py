import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_fchc_kernel(x_ptr, s_ptr, out_ptr,
                      N, H, C,
                      BLOCK_SIZE: tl.constexpr):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    row_base = pid0 * N * H * C
    col_base = pid1 * C

    acc = tl.zeros((BLOCK_SIZE,), dtype=x_ptr.dtype.element_ty)
    for f in range(N):
        offs = (f * H + pid1) * C + tl.arange(0, BLOCK_SIZE)
        mask = tl.arange(0, BLOCK_SIZE) < C
        vals = tl.load(x_ptr + row_base + offs, mask=mask, other=0.0)
        acc += vals

    scale = tl.load(s_ptr)
    acc = acc * scale / N
    ooffs = (pid0 * H + pid1) * C + tl.arange(0, BLOCK_SIZE)
    omask = tl.arange(0, BLOCK_SIZE) < C
    tl.store(out_ptr + ooffs, acc, mask=omask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.register_buffer("scalar_tensor", torch.scalar_tensor(1.0))

    def forward(self, x):
        B, N, H, C = x.shape
        out = torch.empty((B, 1, H, C), device=x.device, dtype=x.dtype)
        scalar = self.scalar_tensor.to(device=x.device, dtype=x.dtype)
        BLOCK_SIZE = 128
        while BLOCK_SIZE < C:
            BLOCK_SIZE *= 2
        out_view = out.view(B, H, C)
        _mean_fchc_kernel[(B, H)](x, scalar, out_view,
                                  N, H, C, BLOCK_SIZE=BLOCK_SIZE)
        return out


batch_size = 16
num_features = 3


def get_inputs():
    x = torch.randn(batch_size, num_features, 256, 256)
    return [x]


def get_init_inputs():
    return [num_features]
