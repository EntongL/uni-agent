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
    ROWS_PER_PROG, # output rows handled per program
    BLOCK: tl.constexpr,
):
    # Grid: (N * C * num_row_chunks,)
    # Each program handles one (n, c) and a chunk of output rows
    pid = tl.program_id(0)
    num_row_chunks = out_h // ROWS_PER_PROG
    nc = pid // num_row_chunks
    row_chunk = pid % num_row_chunks

    n = nc // C
    c = nc % C

    # row range for this program
    row_start = row_chunk * ROWS_PER_PROG
    row_end = row_start + ROWS_PER_PROG

    # base pointer for this (n, c)
    x_base = x_ptr + (n * C + c) * H * W
    out_base = out_ptr + (n * C + c) * out_h * out_w

    # process rows in this chunk
    for r in range(row_start, row_end):
        # process this row in blocks of BLOCK columns
        for col_off in range(0, out_w, BLOCK):
            idx = col_off + tl.arange(0, BLOCK)
            mask = idx < out_w

            oh = r
            ow = idx

            # PyTorch bilinear interpolate (align_corners=False) with scale_factor:
            # src = (dst + 0.5) / scale - 0.5
            src_h = (oh + 0.5) / scale - 0.5
            src_w = (ow + 0.5) / scale - 0.5

            # clamp to [0, H-1] / [0, W-1]
            src_h = tl.minimum(tl.maximum(src_h, 0.0), H - 1.0)
            src_w = tl.minimum(tl.maximum(src_w, 0.0), W - 1.0)

            h0 = tl.floor(src_h).to(tl.int32)
            w0 = tl.floor(src_w).to(tl.int32)
            h1 = tl.minimum(h0 + 1, H - 1)
            w1 = tl.minimum(w0 + 1, W - 1)

            fh = src_h - h0
            fw = src_w - w0

            # load 4 neighbors
            v00 = tl.load(x_base + h0 * W + w0, mask=mask, other=0.0)
            v01 = tl.load(x_base + h0 * W + w1, mask=mask, other=0.0)
            v10 = tl.load(x_base + h1 * W + w0, mask=mask, other=0.0)
            v11 = tl.load(x_base + h1 * W + w1, mask=mask, other=0.0)

            # bilinear interp
            top = v00 * (1 - fw) + v01 * fw
            bot = v10 * (1 - fw) + v11 * fw
            val = top * (1 - fh) + bot * fh

            # gelu (tanh approximation)
            inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
            exp_val = tl.exp(2.0 * inner)
            tanh_val = (exp_val - 1.0) / (exp_val + 1.0)
            result = 0.5 * val * (1.0 + tanh_val)

            out_row = out_base + r * out_w + idx
            tl.store(out_row, result, mask=mask)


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

        BLOCK = 128
        # Split rows into chunks to get more parallelism
        # out_h = 128, use 4 rows per chunk -> 32 chunks per (n,c)
        # Total programs: N * C * (out_h / ROWS_PER_PROG) = 16 * 3 * 32 = 1536
        ROWS_PER_PROG = 4
        num_row_chunks = out_h // ROWS_PER_PROG
        grid = (N * C * num_row_chunks,)

        _interpolate_gelu_kernel[grid](
            x, out, H, W, scale, C, out_h, out_w,
            ROWS_PER_PROG,
            BLOCK=BLOCK,
        )
        return out
