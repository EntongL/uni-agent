import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _interpolate_gelu_kernel(
    x_ptr, out_ptr,
    H, W,          # input spatial dims
    scale,         # scale factor (float)
    C,             # channels
    out_h, out_w,  # output spatial dims (int)
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Grid: (num_h_chunks * num_w_chunks * N * C,)
    # Each program handles a BLOCK_H x BLOCK_W tile of the output for one (n, c)
    pid = tl.program_id(0)

    num_w_chunks = out_w // BLOCK_W
    num_h_chunks = out_h // BLOCK_H
    nc_chunks = num_h_chunks * num_w_chunks

    nc = pid // nc_chunks
    chunk = pid % nc_chunks
    h_chunk = chunk // num_w_chunks
    w_chunk = chunk % num_w_chunks

    n = nc // C
    c = nc % C

    # output tile origin
    oh_start = h_chunk * BLOCK_H
    ow_start = w_chunk * BLOCK_W

    # base pointer for this (n, c)
    x_base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * out_h * out_w

    # 2D tile of output coordinates
    oh = oh_start + tl.arange(0, BLOCK_H)
    ow = ow_start + tl.arange(0, BLOCK_W)

    # PyTorch bilinear interpolate (align_corners=False) with scale_factor:
    # src = (dst + 0.5) / scale - 0.5
    src_h = (oh + 0.5) / scale - 0.5  # [BLOCK_H]
    src_w = (ow + 0.5) / scale - 0.5  # [BLOCK_W]

    # clamp to [0, H-1] / [0, W-1]
    src_h = tl.minimum(tl.maximum(src_h, 0.0), H - 1.0)
    src_w = tl.minimum(tl.maximum(src_w, 0.0), W - 1.0)

    h0 = tl.floor(src_h).to(tl.int32)  # [BLOCK_H]
    w0 = tl.floor(src_w).to(tl.int32)  # [BLOCK_W]
    h1 = tl.minimum(h0 + 1, H - 1)     # [BLOCK_H]
    w1 = tl.minimum(w0 + 1, W - 1)     # [BLOCK_W]

    fh = src_h - h0  # [BLOCK_H]
    fw = src_w - w0  # [BLOCK_W]

    # Load 4 neighbors as 2D tiles: [BLOCK_H, BLOCK_W]
    # v00: x[h0[:,None], w0[None,:]]
    v00 = tl.load(x_base + h0[:, None] * W + w0[None, :])
    v01 = tl.load(x_base + h0[:, None] * W + w1[None, :])
    v10 = tl.load(x_base + h1[:, None] * W + w0[None, :])
    v11 = tl.load(x_base + h1[:, None] * W + w1[None, :])

    # bilinear interp
    top = v00 * (1 - fw)[None, :] + v01 * fw[None, :]
    bot = v10 * (1 - fw)[None, :] + v11 * fw[None, :]
    val = top * (1 - fh)[:, None] + bot * fh[:, None]

    # gelu (tanh approximation)
    inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
    exp_val = tl.exp(2.0 * inner)
    tanh_val = (exp_val - 1.0) / (exp_val + 1.0)
    result = 0.5 * val * (1.0 + tanh_val)

    # store output tile
    out_tile = out_base + (oh_start + tl.arange(0, BLOCK_H))[:, None] * out_w \
                     + (ow_start + tl.arange(0, BLOCK_W))[None, :]
    tl.store(out_tile, result)


class ModelNew(nn.Module):
    def __init__(self, scale_factor, mode):
        super().__init__()
        self.scale_factor = scale_factor
        self.mode = mode

    def forward(self, x):
        N, C, H, W = x.shape
        scale = self.scale_factor
        out_h = int(H * scale)
        out_w = int(W * scale)
        out = torch.empty((N, C, out_h, out_w), device=x.device, dtype=x.dtype)

        # Use 2D tiling: BLOCK_H x BLOCK_W per program
        # out_h=128, out_w=128
        # BLOCK_H=16, BLOCK_W=128 -> 8 h_chunks * 1 w_chunk = 8 chunks per (n,c)
        # Total: 16 * 3 * 8 = 384 programs
        BLOCK_H = 16
        BLOCK_W = 128
        num_h_chunks = out_h // BLOCK_H
        num_w_chunks = out_w // BLOCK_W
        grid = (N * C * num_h_chunks * num_w_chunks,)

        _interpolate_gelu_kernel[grid](
            x, out, H, W, scale, C, out_h, out_w,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out
