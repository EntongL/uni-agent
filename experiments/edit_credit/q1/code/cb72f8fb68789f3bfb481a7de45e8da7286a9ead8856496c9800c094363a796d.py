import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    x_ptr, idx_ptr, out_ptr,
    B, C, H, W,
    N,
    H_IN, W_IN, W_OUT,
):
    b = tl.program_id(0)
    c = tl.program_id(1)

    xbase = x_ptr + (b * C + c) * (H * W)
    ibase = idx_ptr + (b * C + c) * (N * W)
    obase = out_ptr + (b * C + c) * (N * W_OUT)

    j = tl.arange(0, N)
    h = tl.arange(0, H)
    w = tl.arange(0, W)

    # idx [N, H, W]: idx[j, h, w] = indices[b,c,j,h,w]
    idx = tl.load(ibase + j[:, None, None] * W + h[None, :, None] * W + w[None, None, :])
    # gather: G[j, h, w] = x[b, c, idx[j,h,w], w]
    G = tl.load(xbase + idx * W + w[None, None, :])

    for ho in tl.range(H_IN):
        for wo in tl.range(W_OUT):
            hs = (h >= ho * H_IN) & (h < (ho + 1) * H_IN)
            ws = (w >= wo * W_IN) & (w < (wo + 1) * W_IN)
            m = hs[None, :, None] & ws[None, None, :]
            win = tl.where(m, G, 0)
            s = tl.sum(win) / (H_IN * W_IN)
            o = wo * W_OUT + ho
            tl.store(obase + j * W_OUT + o, s)


class ModelNew(nn.Module):
    def __init__(self, num_features, gather_dim, pool_output_size):
        super().__init__()
        self.num_features = num_features
        self.gather_dim = gather_dim
        self.pool = nn.AdaptiveAvgPool2d(pool_output_size)
        self.pool_output_size = pool_output_size

    def forward(self, x, indices):
        x = x.contiguous()
        indices = indices.contiguous()
        B, C, H, W = x.shape
        N = self.num_features
        H_OUT, W_OUT = self.pool_output_size
        H_IN = H // H_OUT
        W_IN = W // W_OUT

        dev = x.device
        out = torch.empty((B, C, N, W_OUT), device=dev, dtype=x.dtype)

        _gather_pool_kernel[(B, C)](
            x, indices, out,
            B, C, H, W, N,
            H_IN, W_IN, W_OUT,
        )
        return out
