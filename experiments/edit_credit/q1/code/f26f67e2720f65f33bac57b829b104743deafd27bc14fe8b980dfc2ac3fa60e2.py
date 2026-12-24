import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_adaptive_pool_kernel(
    x_ptr, ind_ptr, out_ptr,
    B, C, H, W, K, PO,
    BLOCK_K: tl.constexpr, BLOCK_W: tl.constexpr,
):
    b = tl.program_id(0)
    c = tl.program_id(1)
    po = tl.program_id(2)
    pw = tl.program_id(3)

    ks = tl.arange(0, BLOCK_K)
    ws = tl.arange(0, BLOCK_W)
    mask2d = (ks[:, None] < K) & (ws[None, :] < W)

    # input base for x[b, c, :, :]
    xb = x_ptr + (b * C + c) * H * W
    # indices base for ind[b, c, :, :]
    ib = ind_ptr + (b * C + c) * K * W

    # spatial bin start (adaptive avg pool mapping, integer floor)
    ks0 = (po * K) // PO
    ws0 = (pw * W) // PO
    ks1 = ((po + 1) * K) // PO
    ws1 = ((pw + 1) * W) // PO

    total = tl.zeros((BLOCK_K, BLOCK_W), dtype=tl.float32)
    count = tl.zeros((BLOCK_K, BLOCK_W), dtype=tl.float32)
    for h in range(ks0, ks1):
        for w in range(ws0, ws1):
            idx = tl.load(ib + ks * W + w, mask=(ks < K), other=0)
            val = tl.load(xb + idx[:, None] * W + ws[None, :],
                          mask=mask2d, other=0.0)
            total += val
            count += (mask2d & (ws[None, :] == w)).to(tl.float32)
    total = tl.sum(total, 0)  # over K axis -> (BLOCK_W,)
    outv = total / tl.maximum(count, 1.0)
    ob = out_ptr + ((b * C + c) * PO + po) * PO + pw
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
        grid = (B, C, po, pw)
        _gather_adaptive_pool_kernel[grid](
            x, indices, out,
            B, C, H, W, K, po,
            BLOCK_K=BLOCK_K, BLOCK_W=BLOCK_W,
        )
        return out
