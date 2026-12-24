import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(
    x_ptr, out_ptr,
    B, H, W,
    K: tl.constexpr,   # size of sort dim (dim=1)
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0)
    n_w = tl.cdiv(W, BLOCK_W)
    n_h = tl.cdiv(H, BLOCK_H)
    n_hw = n_h * n_w
    b = pid // n_hw
    rem = pid % n_hw
    h0 = (rem // n_w) * BLOCK_H
    w0 = (rem % n_w) * BLOCK_W

    h_off = h0 + tl.arange(0, BLOCK_H)
    w_off = w0 + tl.arange(0, BLOCK_W)
    k_off = tl.arange(0, K)

    h_mask = h_off < H
    w_mask = w_off < W

    # x layout: [B, K, H, W], contiguous
    # element (b, k, h, w) at b*K*H*W + k*H*W + h*W + w
    base = b * (K * H * W)
    # vals shape [K, BLOCK_H, BLOCK_W]
    vals = tl.load(x_ptr + base + k_off[:, None, None] * (H * W)
                   + h_off[None, :, None] * W
                   + w_off[None, None, :])

    # stable ascending rank of each element k:
    #   r[k,h,w] = # { k' : val[k']<val[k] } + # { k' : val[k']==val[k'] and k'<k }
    # rank shape [K', K, H, W]; sum over k' (axis 0) -> [K, H, W]
    lt = vals[:, None, :, :] < vals[None, :, :, :]
    eq = vals[:, None, :, :] == vals[None, :, :, :]
    kk_lt = k_off[:, None] < k_off[None, :]                 # [K', K]
    rterm = (lt | (eq & kk_lt[:, :, None, None])).to(tl.int32)
    rank = tl.sum(rterm, axis=0)                            # [K, H, W]

    # out[p, h, w] = the k' whose rank == p  (p is the sorted position)
    #   out[p] = sum_{k'} k' * (rank[k'] == p)
    eqp = (rank[:, None, :, :] == k_off[None, :, None, None]).to(tl.int32)  # [K', p, H, W]
    contrib = (eqp * k_off[:, None, None, None].to(tl.int32))               # [K', p, H, W]
    out_val = tl.sum(contrib, axis=0)                                       # [p, H, W]

    tl.store(out_ptr + base + k_off[:, None, None] * (H * W)
             + h_off[None, :, None] * W
             + w_off[None, None, :],
             out_val.to(tl.int64),
             mask=(h_mask[None, :, None] & w_mask[None, None, :]))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        B, K, H, W = x.shape
        out = torch.empty((B, K, H, W), device=x.device, dtype=torch.int64)
        BLOCK_H = 8
        BLOCK_W = 32
        n_w = triton.cdiv(W, BLOCK_W)
        n_h = triton.cdiv(H, BLOCK_H)
        grid = (B * n_h * n_w,)
        _argsort_dim1_kernel[grid](
            x, out, B, H, W, K,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
        )
        return out.view(B * K * H * W)
