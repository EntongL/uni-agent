import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _topk_kernel(X_ptr, O_ptr, M,
                 BLK_M: tl.constexpr,
                 W: tl.constexpr,
                 K: tl.constexpr,
                 KP2: tl.constexpr):
    pid = tl.program_id(0)
    m_start = pid * BLK_M
    m_offsets = tl.arange(0, BLK_M)
    w_offsets = tl.arange(0, W)

    row_mask = (m_start + m_offsets) < M

    # Load 2D tile (BLK_M, W) - W is power of 2 so no w_mask needed
    load_mask = row_mask[:, None]
    x_ptrs = X_ptr + (m_start + m_offsets[:, None]) * W + w_offsets[None, :]
    x_tile = tl.load(x_ptrs, mask=load_mask, other=float('-inf'))

    x_work = x_tile
    k_indices = tl.arange(0, KP2)
    res = tl.full((BLK_M, KP2), float('-inf'), dtype=x_tile.dtype)

    for ki in tl.range(0, K):
        row_max = tl.max(x_work, axis=1)
        row_amax = tl.argmax(x_work, axis=1)
        ki_sel = (k_indices[None, :] == ki)
        res = tl.where(ki_sel, row_max[:, None], res)
        sel_mask = (w_offsets[None, :] == row_amax[:, None])
        x_work = tl.where(sel_mask, float('-inf'), x_work)

    store_mask = row_mask[:, None] & (k_indices[None, :] < K)
    o_ptrs = O_ptr + (m_start + m_offsets[:, None]) * K + k_indices[None, :]
    tl.store(o_ptrs, res, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.k
        x_shape = list(x.shape)
        ndim = len(x_shape)

        if ndim > 1 and x_shape[self.dim] == 1:
            sq_shape = x_shape[:self.dim] + x_shape[self.dim+1:]
        else:
            sq_shape = x_shape

        W = sq_shape[-1]
        M = 1
        for s in sq_shape[:-1]:
            M *= s

        x_2d = x.contiguous().view(M, W)
        out_2d = torch.empty((M, K), device=x.device, dtype=x.dtype)

        W_P2 = triton.next_power_of_2(W)
        KP2 = triton.next_power_of_2(K)
        BLK_M = 32

        if W_P2 == W:
            grid = (triton.cdiv(M, BLK_M),)
            _topk_kernel[grid](x_2d, out_2d, M,
                               BLK_M=BLK_M, W=W, K=K, KP2=KP2)
        else:
            # Pad W to power of 2
            x_padded = torch.full((M, W_P2), float('-inf'), device=x.device, dtype=x.dtype)
            x_padded[:, :W] = x_2d
            grid = (triton.cdiv(M, BLK_M),)
            _topk_kernel[grid](x_padded, out_2d, M,
                               BLK_M=BLK_M, W=W_P2, K=K, KP2=KP2)

        out_shape = list(sq_shape[:-1]) + [K]
        return out_2d.view(out_shape)
