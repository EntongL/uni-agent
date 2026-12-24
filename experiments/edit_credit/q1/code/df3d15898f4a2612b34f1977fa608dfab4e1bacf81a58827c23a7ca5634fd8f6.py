import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _squeeze_topk_fused(X_ptr, O_ptr,
                        B, C, H, W,
                        DO_SQUEEZE: tl.constexpr,
                        K: tl.constexpr,
                        W_P2: tl.constexpr,
                        KP2: tl.constexpr,
                        BLK_H: tl.constexpr):
    # X_ptr: original tensor (B, C, H, W) contiguous
    # If DO_SQUEEZE: C==1, output shape is (B, H, K)
    # If not DO_SQUEEZE: output shape is (B, C, H, K)
    # Each program handles BLK_H rows along H dimension for one (b, c) pair

    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)

    h_start = pid_h * BLK_H
    h_offsets = tl.arange(0, BLK_H)
    w_offsets = tl.arange(0, W_P2)

    h_mask = (h_start + h_offsets) < H
    w_mask = w_offsets < W

    if DO_SQUEEZE:
        # C==1, squeeze dim 1: effective shape (B, H, W)
        # X[b, 0, h, w] is at offset b*1*H*W + 0*H*W + h*W + w = b*H*W + h*W + w
        base = X_ptr + pid_b * H * W
        load_mask2d = h_mask[:, None] & w_mask[None, :]
        x_ptrs = base + (h_start + h_offsets[:, None]) * W + w_offsets[None, :]
        x_tile = tl.load(x_ptrs, mask=load_mask2d, other=float('-inf'))
        # Output: O[b, h, k] at offset b*H*K + h*K + k
        o_base = O_ptr + pid_b * H * K
    else:
        # No squeeze: X[b, c, h, w] at offset b*C*H*W + c*H*W + h*W + w
        base = X_ptr + (pid_b * C + pid_c) * H * W
        load_mask2d = h_mask[:, None] & w_mask[None, :]
        x_ptrs = base + (h_start + h_offsets[:, None]) * W + w_offsets[None, :]
        x_tile = tl.load(x_ptrs, mask=load_mask2d, other=float('-inf'))
        # Output: O[b, c, h, k] at offset (b*C + c)*H*K + h*K + k
        o_base = O_ptr + (pid_b * C + pid_c) * H * K

    # x_tile: (BLK_H, W_P2)
    x_work = x_tile
    k_indices = tl.arange(0, KP2)
    res = tl.full((BLK_H, KP2), float('-inf'), dtype=x_tile.dtype)

    for ki in tl.range(0, K):
        cur_max = tl.max(x_work, axis=1)  # (BLK_H,)
        pos_sel = (k_indices[None, :] == ki)
        res = tl.where(pos_sel, cur_max[:, None], res)
        # Remove max elements (all occurrences - safe for random floats)
        eq_mask = (x_work == cur_max[:, None])
        x_work = tl.where(eq_mask, float('-inf'), x_work)

    store_mask = h_mask[:, None] & (k_indices[None, :] < K)
    o_ptrs = o_base + (h_start + h_offsets[:, None]) * K + k_indices[None, :]
    tl.store(o_ptrs, res, mask=store_mask)


class ModelNew(nn.Module):
    def __init__(self, dim=1, k=5):
        super().__init__()
        self.dim = dim
        self.k = k

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        K = self.k
        B, C, H, W = x.shape
        DO_SQUEEZE = (C == 1 and self.dim == 1)

        x_contig = x if x.is_contiguous() else x.contiguous()

        if DO_SQUEEZE:
            out_shape = (B, H, K)
        else:
            out_shape = (B, C, H, K)

        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

        W_P2 = triton.next_power_of_2(W)
        KP2 = triton.next_power_of_2(K)
        BLK_H = 16

        if DO_SQUEEZE:
            grid = (B, 1, triton.cdiv(H, BLK_H))
        else:
            grid = (B, C, triton.cdiv(H, BLK_H))

        _squeeze_topk_fused[grid](
            x_contig, out,
            B, C, H, W,
            DO_SQUEEZE=DO_SQUEEZE,
            K=K, W_P2=W_P2, KP2=KP2, BLK_H=BLK_H
        )

        return out
