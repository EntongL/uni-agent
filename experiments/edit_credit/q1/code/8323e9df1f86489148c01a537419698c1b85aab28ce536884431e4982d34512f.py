import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _pad_sign_kernel(
    x_ptr, out_ptr,
    H, W,
    H_out, W_out,
    pad_t, pad_l,
    BLOCK_SIZE: tl.constexpr,
):
    row0 = tl.program_id(0)          # global row = b * C + c
    W_start = tl.program_id(1) * BLOCK_SIZE

    W_offsets = W_start + tl.arange(0, BLOCK_SIZE)
    W_in = W_offsets - pad_l         # source x width index

    x_row_base = x_ptr + row0 * H * W
    out_row_base = out_ptr + row0 * H_out * W_out

    h_start = 0
    while h_start < H_out:
        H_offsets = h_start + tl.arange(0, BLOCK_SIZE)
        H_in = H_offsets - pad_t     # source x height index

        hmask = H_offsets < H_out
        wmask = W_offsets < W_out

        valid2d = hmask[:, None] & wmask[None, :]
        in_bounds2d = ((H_in >= 0) & (H_in < H))[:, None] & ((W_in >= 0) & (W_in < W))[None, :]
        xmask2d = valid2d & in_bounds2d

        offs2d = H_in[:, None] * W + W_in[None, :]
        x_vals = tl.load(x_row_base + offs2d, mask=xmask2d, other=0.0)
        x_vals = tl.reshape(x_vals, (BLOCK_SIZE,))

        res = tl.where(x_vals > 0, 1.0, tl.where(x_vals < 0, -1.0, 0.0))

        tl.store(out_row_base + H_offsets, res, mask=hmask)
        h_start += BLOCK_SIZE


class ModelNew(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x):
        pad_t, pad_b, pad_l, pad_r = self.value
        N, C, H, W = x.shape
        H_out = H + pad_t + pad_b
        W_out = W + pad_l + pad_r

        out = torch.empty((N, C, H_out, W_out), dtype=x.dtype, device=x.device)

        total_rows = N * C
        BLOCK = 128
        grid = (total_rows, triton.cdiv(W_out, BLOCK))
        _pad_sign_kernel[grid](
            x, out,
            H, W,
            H_out, W_out,
            pad_t, pad_l,
            BLOCK_SIZE=BLOCK,
        )
        return out
