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
    I_STRIDE: tl.constexpr,
    J_STRIDE: tl.constexpr,
    W_TILE: tl.constexpr,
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

    i0 = oh * I_STRIDE
    j0 = ow * J_STRIDE

    x_base = x_ptr + (cb * C + c) * (H * W)
    idx_base = idx_ptr + ((cb * C + c) * NF) * W

    # element offsets, all 2D tensors
    x_j = tl.arange(0, W_TILE) + j0 * W
    x_j2 = tl.broadcast_to(x_j[None, :], (I_STRIDE, W_TILE))
    xoff = tl.arange(0, I_STRIDE) * H_STRIDE + x_j2          # [I_STRIDE, W_TILE]

    idx_i = tl.arange(0, I_STRIDE) * W + i0 * W
    idx_j = tl.arange(0, W_TILE) + j0 * W
    idx_tile = tl.broadcast_to(idx_i[:, None], (I_STRIDE, W_TILE)) \
             + tl.broadcast_to(idx_j[None, :], (I_STRIDE, W_TILE))

    # per-i sum over the J_STRIDE width positions
    total = tl.zeros((I_STRIDE,), dtype=x_ptr.dtype.element_ty)

    for jt in range(0, J_STRIDE, W_TILE):
        src = tl.load(x_base + xoff + jt * W)                # [I_STRIDE, W_TILE]
        dst = tl.load(idx_base + idx_tile + jt * W)          # [I_STRIDE, W_TILE]
        g = tl.gather(src, dst, axis=0)                      # [I_STRIDE, W_TILE]
        total += tl.sum(g, axis=1)                           # [I_STRIDE]

    mean_row = total / J_STRIDE
    out_val = tl.sum(mean_row) / I_STRIDE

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
        indices = indices.contiguous().to(x.dtype)
        B, C, H, W = x.shape
        OH, OW = self.pool_output_size
        NF = self.num_features
        dev = x.device
        out = torch.empty((B, C, OH, OW), dtype=x.dtype, device=dev)

        I_STRIDE = H // OH
        J_STRIDE = W // OW
        W_TILE = 64
        grid = (OH * OW, C * B, 1)
        _gather_adaptive_avgpool_kernel[grid](
            x, indices, out,
            H, W, OH, OW,
            C, B, NF,
            H * W,
            I_STRIDE,
            J_STRIDE,
            W_TILE,
        )
        return out
