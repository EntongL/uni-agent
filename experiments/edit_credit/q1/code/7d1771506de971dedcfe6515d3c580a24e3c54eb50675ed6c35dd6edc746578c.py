import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_kernel(x1_ptr, x2_ptr, out_ptr,
                  B, D1, D2, cat_dim,
                  BR: tl.constexpr, BC: tl.constexpr):
    r0 = tl.program_id(0)
    b0 = tl.program_id(1)

    rr = r0 + tl.arange(0, BR)
    bb = b0 + tl.arange(0, BC)

    # out is (D1+D2, B); out[r, b]
    # r < D1 -> x1[b, r]; r >= D1 -> x2[b, r-D1]
    # source shape (B, dim). src_row = bb (batch), src_col = rr or rr-D1

    out_r = rr[:, None]  # (BR, 1)
    out_b = bb[None, :]  # (1, BC)

    is_x1 = rr < D1
    col_x1 = rr - D1  # may be negative for x1 rows

    # compute per-row which source
    # build value tile (BR, BC)
    rr_col = rr[:, None]          # (BR,1)
    bb_row = bb[None, :]          # (1,BC)

    # out addr
    out_off = out_r * B + out_b
    out_mask = (rr[:, None] < (D1 + D2)) & (bb[None, :] < B)

    # We need elementwise selection across rows.
    # Load from x1: x1[b, c] = x1_ptr[b*B + c] where b=bb, c=rr (only valid rr<D1)
    # Load from x2: x2[b, c] = x2_ptr[b*B + c] where b=bb, c=rr-D1 (valid rr>=D1)
    c1 = rr[:, None]                      # (BR,1)
    c2 = (rr - D1)[:, None]               # (BR,1)
    b_row = bb[None, :]                   # (1,BC)

    # x1 tile: valid when c1 < D1 and c1 >=0 and b_row < B
    x1_mask = (c1 < D1) & (c1 >= 0) & (b_row < B) & (rr[:, None] < (D1 + D2))
    x1_val = tl.load(x1_ptr + b_row * D1 + c1, mask=x1_mask, other=0.0)

    # x2 tile: valid when c2 < D2 and c2>=0
    x2_mask = (c2 < D2) & (c2 >= 0) & (b_row < B) & (rr[:, None] < (D1 + D2))
    x2_val = tl.load(x2_ptr + b_row * D2 + c2, mask=x2_mask, other=0.0)

    is_x1_2d = (rr[:, None] < D1) & (rr[:, None] >= 0)
    val = tl.where(is_x1_2d, x1_val, x2_val)

    tl.store(out_ptr + out_off, val, mask=out_mask)


class ModelNew(nn.Module):
    def __init__(self, dim1, dim2, cat_dim):
        super().__init__()
        self.dim1 = dim1
        self.dim2 = dim2
        self.cat_dim = cat_dim

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        B = x1.shape[0]
        D1 = x1.shape[1]
        D2 = x2.shape[1]

        if self.cat_dim == 1:
            out_shape = (D1 + D2, B)
            dev = x1.device
            out = torch.empty(out_shape, dtype=x1.dtype, device=dev)

            BR = 16
            BC = 16
            r_tiles = triton.cdiv(D1 + D2, BR)
            b_tiles = triton.cdiv(B, BC)
            grid = (r_tiles, b_tiles)
            _cat_t_kernel[grid](x1, x2, out, B, D1, D2, self.cat_dim, BR=BR, BC=BC)
            return out
        else:
            # general fallback for other cat_dim semantics matching torch
            x = torch.cat((x1, x2), dim=self.cat_dim)
            return torch.t(x)


if __name__ == "__main__":
    torch.manual_seed(0)
    dim1, dim2, cat_dim, batch_size = 64, 128, 1, 32
    x1 = torch.randn(batch_size, dim1)
    x2 = torch.randn(batch_size, dim2)
    ref = torch.t(torch.cat((x1, x2), dim=cat_dim))
    m = ModelNew(dim1, dim2, cat_dim)
    got = m(x1, x2)
    print("max err", (ref - got).abs().max().item())
    print("shape", got.shape, "ref", ref.shape)
