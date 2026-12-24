import torch
import triton
import triton.language as tl


@triton.jit
def _max_log2_kernel(x_ptr, out_ptr,
                     DIM1: tl.constexpr, DIM2: tl.constexpr, DIM3: tl.constexpr,
                     BLOCK_DIM3: tl.constexpr):
    # x shape: [64, 128, 512, 1024]
    # out shape: [64, 1, 512, 1024], flattened size = 64*512*1024
    # Each program handles one (batch, d2) pair
    # grid = 64 * 512 = 32768 programs
    pid = tl.program_id(0)
    batch = pid // DIM2
    d2 = pid % DIM2
    # x index for [batch, c, d2, d3] = batch*DIM1*DIM2*DIM3 + c*DIM2*DIM3 + d2*DIM3 + d3
    # out index for [batch, 0, d2, d3] = batch*DIM2*DIM3 + d2*DIM3 + d3
    x_base = batch * DIM1 * DIM2 * DIM3 + d2 * DIM3
    out_base = batch * DIM2 * DIM3 + d2 * DIM3
    for d3_off in range(0, DIM3, BLOCK_DIM3):
        # Load [DIM1, BLOCK_DIM3] tile from x
        # x[batch, c, d2, d3_off + i] for c in [0,DIM1), i in [0,BLOCK_DIM3)
        vals = tl.load(x_ptr + x_base
                        + tl.arange(0, DIM1)[:, None] * DIM2 * DIM3
                        + d3_off + tl.arange(0, BLOCK_DIM3)[None, :])
        # max over dim1 axis (axis 0)
        m = tl.max(vals, axis=0)  # shape [BLOCK_DIM3]
        result = tl.log2(m)
        tl.store(out_ptr + out_base + d3_off + tl.arange(0, BLOCK_DIM3),
                 result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        dim0, dim1, dim2, dim3 = shape[0], shape[1], shape[2], shape[3]
        out = torch.empty((dim0, 1, dim2, dim3), dtype=x.dtype, device=x.device)
        BLOCK_DIM3 = 128
        grid = (dim0 * dim2,)
        _max_log2_kernel[grid](
            x, out,
            DIM1=dim1, DIM2=dim2, DIM3=dim3,
            BLOCK_DIM3=BLOCK_DIM3,
            num_warps=4,
        )
        return out
