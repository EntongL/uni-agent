import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _unfold_kernel(inp, out,
                   B, H, W,
                   H_out, W_out,
                   k, s, pad,
                   C: tl.constexpr,
                   K2: tl.constexpr,
                   BLOCK_W: tl.constexpr):
    pid = tl.program_id(0)
    n_w_tiles = tl.cdiv(W_out, BLOCK_W)
    tile_w = pid % n_w_tiles
    base = pid // n_w_tiles
    h_out = base % H_out
    b = base // H_out

    w_base = tile_w * BLOCK_W
    w_offs = w_base + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W_out

    kk = tl.arange(0, K2)
    kh = kk // k
    kw = kk % k
    k_mask = kk < k * k

    c_offs = tl.arange(0, C)

    ih = h_out * s + kh - pad          # [K2]
    iw = w_offs[:, None] + kw[None, :] - pad   # [BLOCK_W, K2]
    ic = c_offs                         # [C]

    base_b = b * (C * H * W)
    ptr = inp + base_b + ic[None, :, None] * (H * W) + ih[None, None, :] * W + iw[:, None, :]
    h_mask2 = (ih >= 0) & (ih < H)
    w_mask2 = (iw >= 0) & (iw < W)
    load_mask = (w_mask[:, None, None] & k_mask[None, None, :] &
                 h_mask2[None, None, :] & w_mask2[:, None, :])
    vals = tl.load(ptr, mask=load_mask, other=0.0)

    col = c_offs[None, :, None] * K2 + kk[None, None, :]
    row_idx = h_out * W_out + w_offs[:, None, None]
    out_ptrs = out + row_idx * (C * K2) + col
    tl.store(out_ptrs, vals, mask=(w_mask[:, None, None] & k_mask[None, None, :]))


class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, start: int, end: int, step: int, input_tensor: torch.Tensor):
        B, C, H, W = input_tensor.shape
        k = self.kernel_size
        s = self.stride
        pad = self.padding
        H_out = (H + 2 * pad - k) // s + 1
        W_out = (W + 2 * pad - k) // s + 1
        K2 = k * k
        out = torch.empty((B, H_out * W_out, C * K2),
                          device=input_tensor.device, dtype=input_tensor.dtype)

        BLOCK_W = 32
        n_w_tiles = triton.cdiv(W_out, BLOCK_W)
        grid = (B * H_out * n_w_tiles,)
        _unfold_kernel[grid](
            input_tensor, out,
            B, H, W,
            H_out, W_out,
            k, s, pad,
            C=C,
            K2=K2,
            BLOCK_W=BLOCK_W,
        )
        return out
