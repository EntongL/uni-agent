import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _prelu_relu6_loop_kernel(X, W, OUT,
                             total_elements, F, HW,
                             BLOCK_SIZE: tl.constexpr):
    start_pid = tl.program_id(0)
    step_size = tl.num_programs(0)
    block_idx = start_pid
    block_size = BLOCK_SIZE
    _staged = tl.zeros((BLOCK_SIZE,), dtype=X.dtype.element_ty)

    while block_idx * block_size < total_elements:
        offset = block_idx * block_size + tl.arange(0, block_size)
        _x = tl.load(X + offset, mask=offset < total_elements)
        rf = offset // HW
        f_idx = rf % F
        _w = tl.load(W + f_idx, mask=offset < total_elements)
        _prelu = tl.where(_x > 0, _x, _w * _x)
        _relu6 = tl.minimum(tl.maximum(_prelu, 0.0), 6.0)
        tl.store(OUT + offset, _relu6, mask=offset < total_elements)
        block_idx += step_size


class ModelNew(nn.Module):
    def __init__(self, num_features, slope_init):
        super().__init__()
        self.num_features = num_features
        self.slope_init = slope_init
        self.weight = nn.Parameter(torch.full((num_features,), slope_init, dtype=torch.float32))

    def forward(self, x):
        B, F, H, W = x.shape
        HW = H * W
        total_elements = B * F * HW
        x_flat = x.contiguous().view(-1)
        out_flat = torch.empty_like(x_flat)

        BLOCK_SIZE = 1024
        _num_ctas = 256
        grid = (_num_ctas,)
        _prelu_relu6_loop_kernel[grid](
            x_flat, self.weight, out_flat,
            total_elements, F, HW,
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out_flat.view(B, F, H, W)
