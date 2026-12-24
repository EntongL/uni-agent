import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cat_t_flat(x1_ptr, x2_ptr, out_ptr,
                B, D1, D2,
                R: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = R * B
    mask = offs < total
    r = offs // B
    b = offs % B
    in_x1 = r < D1
    c1 = r
    c2 = r - D1
    x1_off = b * D1 + c1
    x2_off = b * D2 + c2
    v1 = tl.load(x1_ptr + x1_off, mask=mask & in_x1 & (c1 < D1), other=0.0)
    v2 = tl.load(x2_ptr + x2_off, mask=mask & (~in_x1) & (c2 < D2), other=0.0)
    val = tl.where(in_x1, v1, v2)
    tl.store(out_ptr + offs, val, mask=mask)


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
            R = D1 + D2
            out_shape = (R, B)
            dev = x1.device
            out = torch.empty(out_shape, dtype=x1.dtype, device=dev)
            total = R * B
            BLOCK = 1024
            grid = (triton.cdiv(total, BLOCK),)
            _cat_t_flat[grid](x1, x2, out, B, D1, D2, R=R, BLOCK=BLOCK)
            return out
        else:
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
    print("shape", tuple(got.shape), "ref", tuple(ref.shape))
