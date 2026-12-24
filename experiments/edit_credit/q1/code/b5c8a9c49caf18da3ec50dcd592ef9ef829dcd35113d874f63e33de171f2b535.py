import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_pool_kernel(
    x_ptr, ind_ptr, out_ptr,
    B, C, H, W, K, PO, PW,
    INVCOUNT,
    BLOCK_K: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_bc = tl.program_id(0)
    o = tl.program_id(1)   # output feature index (0..K//PO)
    p = tl.program_id(2)   # output width index (0..W//PW)
    b = pid_bc // C
    c = pid_bc % C

    ks = tl.arange(0, BLOCK_K)
    ws = tl.arange(0, BLOCK_W)
    mask2d = (ks[:, None] < K) & (ws[None, :] < W)

    xb = x_ptr + (b * C + c) * H * W
    ib = ind_ptr + (b * C + c) * K * W

    ks0 = (o * K) // PO
    ks1 = ((o + 1) * K) // PO
    ws0 = (p * W) // PW
    ws1 = ((p + 1) * W) // PW

    total = tl.zeros((BLOCK_K, BLOCK_W), dtype=tl.float32)
    for h in range(ks0, ks1):
        for w in range(ws0, ws1):
            idx = tl.load(ib + ks * W + w, mask=(ks < K), other=0)
            val = tl.load(xb + idx[:, None] * W + ws[None, :],
                          mask=mask2d, other=0.0)
            total += val
    total = tl.sum(total, 0)  # over K axis -> (BLOCK_W,)
    outv = total * INVCOUNT
    ob = out_ptr + ((b * C + c) * PO + o) * PW + p
    tl.store(ob + ws, outv, mask=(ws < W))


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
        K = self.num_features
        po, pw = self.pool_output_size
        out = torch.empty((B, C, po, pw), dtype=x.dtype, device=x.device)
        BLOCK_K = max(triton.next_power_of_2(K), 1)
        BLOCK_W = max(triton.next_power_of_2(W), 1)

        # gather output (B,C,K,W) is square-pooled to (po,pw); bin sizes uniform
        ks0 = 0
        ks1 = (K + po - 1) // po
        ws0 = 0
        ws1 = (W + pw - 1) // pw
        count = float(K * ks1 * ws1)
        invcount = 1.0 / count

        grid = (B * C, po, pw)
        _gather_adaptive_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, K, po, pw,
            invcount,
            BLOCK_K=BLOCK_K, BLOCK_W=BLOCK_W,
        )
        return out
