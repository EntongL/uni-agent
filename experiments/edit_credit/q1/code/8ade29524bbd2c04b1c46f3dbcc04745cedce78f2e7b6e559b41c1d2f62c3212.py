import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_avgpool_kernel(
    x_ptr, idx_ptr, out_ptr,
    H, W, OH, OW,
    C, N, NF,
    H_STRIDE,   # H * W (stride of gather-dim element)
    W_TILE,
):
    pid = tl.program_id(0)
    # grid: (OH * OW, C, N)
    oh_ow = pid
    pid_co = tl.program_id(1)
    b = tl.program_id(2)

    oh = oh_ow // OW
    ow = oh_ow % OW

    c = pid_co % C
    cb = pid_co // C

    x_base = x_ptr + (cb * C + c) * (H * W)
    idx_base = idx_ptr + ((cb * C + c) * NF) * W

    i0 = oh * (H // OH)
    j0 = ow * (W // OW)
    i_stride = H // OH
    j_stride = W // OW

    # block of i indices (gather-dim, contiguous) and j range (width, contiguous)
    i_idx = i0 + tl.arange(0, i_stride)          # [i_stride]
    j_idx = j0 + tl.arange(0, W_TILE)            # [W_TILE]

    # per (i, j_tile) element count
    total = tl.zeros((i_stride,), dtype=x_ptr.dtype.element_ty)

    for jt in range(0, j_stride, W_TILE):
        j_cur = j0 + jt + tl.arange(0, W_TILE)   # [W_TILE]
        # index values: idx[c, i, j_cur]
        idx2d = idx_base + i_idx[:, None] * W + j_cur[None, :]   # [i_stride, W_TILE]
        # gather: x[c, i, i_idx] -> x_base + i_idx*H_STRIDE + j_cur
        gathered = tl.load(x_base + idx2d * H_STRIDE)            # [i_stride, W_TILE]
        total += tl.sum(gathered, axis=1)                        # [i_stride]

    count = i_stride * j_stride
    mean = total / count
    out_val = tl.sum(mean)

    out_off = ((cb * OH + oh) * OW + ow)
    tl.store(out_ptr + out_off, out_val)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        OH, OW = self.pool_output_size
        NF = self.num_features
        dev = x.device
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=dev)

        W_TILE = 64
        grid = (OH * OW, C * B, 1)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            H, W, OH, OW,
            C, B, NF,
            H * W,
            W_TILE,
        )
        return out
