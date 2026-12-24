import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gather_pool_kernel(
    X, IND, OUT,
    M, N, S, T,
    PO,
    H_out, W_out,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_hw = tl.program_id(2)

    pid_h = pid_hw // W_out
    pid_w = pid_hw % W_out

    # 1-element tiles: Triton 3.5+ rejects scalar-tensor tl.load, so every load
    # must carry at least a 1-wide block index (the canonical cudallm idiom).
    one = tl.arange(0, 1)

    h0 = (pid_h * H_out) // PO
    h1 = ((pid_h + 1) * H_out) // PO
    w0 = (pid_w * W_out) // PO
    w1 = ((pid_w + 1) * W_out) // PO

    acc = tl.zeros((1, 1), tl.float32)
    for i in range(h0, h1):
        ih = i + pid_m * S
        for j in range(w0, w1):
            iw = j + pid_n * T
            val = tl.load(IND + (iw * N + ih) * M + pid_m + one)
            xv = tl.load(X + pid_m * S * T + ih * T + iw + one)
            idx2d = tl.where(val == iw, xv, 0.0)
            acc += idx2d
    cnt = (h1 - h0) * (w1 - w0)
    res = tl.sum(acc) / cnt

    ob = OUT + (pid_m * H_out + pid_h) * W_out + pid_w
    tl.store(ob + one, res)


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
        PO = self.num_features
        Ho, Wo = self.pool_output_size
        out = torch.empty((B, C, Ho, Wo), device=x.device, dtype=x.dtype)

        grid = (B, C, Ho * Wo)
        _gather_pool_kernel[grid](
            x, indices, out,
            B, C, H, W,
            PO,
            Ho, Wo,
        )
        return out
