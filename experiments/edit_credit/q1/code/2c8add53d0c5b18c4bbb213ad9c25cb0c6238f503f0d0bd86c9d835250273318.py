import torch
import triton
import triton.language as tl


@triton.jit
def _meshgrid_arange_relu_kernel(x_ptr, y_ptr, out_ptr,
                                 N: tl.constexpr, C: tl.constexpr,
                                 H: tl.constexpr, W: tl.constexpr,
                                 BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    total_planes = N * C
    for plane in range(pid, total_planes, npid):
        n = plane // C
        c = plane % C
        plane_base = (n * C + c) * H * W
        h_offsets = tl.arange(0, BLOCK_H)
        w_offsets = tl.arange(0, BLOCK_W)
        for h0 in range(0, H, BLOCK_H):
            for w0 in range(0, W, BLOCK_W):
                h_idx = h0 + h_offsets
                w_idx = w0 + w_offsets
                mask = (h_idx[:, None] < H) & (w_idx[None, :] < W)
                ptr_off = plane_base + h_idx[:, None] * W + w_idx[None, :]
                yv = tl.load(y_ptr + ptr_off, mask=mask, other=0.0)
                # reference: out = x + grid_x; out = y + grid_y (second overwrites)
                # grid_y[i,j] = j (column index from meshgrid indexing="ij")
                out_val = yv + w_idx[None, :]
                out_val = tl.maximum(out_val, 0.0)
                tl.store(out_ptr + ptr_off, out_val, mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self, device):
        super(ModelNew, self).__init__()
        self.device = device

    def forward(self, x, y):
        out = torch.empty_like(x)
        N, C, H, W = x.shape
        BLOCK_H = 32
        BLOCK_W = 32
        grid = (256,)
        _meshgrid_arange_relu_kernel[grid](
            x, y, out,
            N=N, C=C, H=H, W=W,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
