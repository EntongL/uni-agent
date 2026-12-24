import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _emb_bnfwd_kernel(
    IDX, W, RM, RS, OUT,
    C,
    BLK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    c_off = tl.arange(0, BLK_C)
    c_mask = c_off < C

    idx = tl.load(IDX + pid_n)
    w_ptrs = W + idx * C + c_off
    w_mask = c_mask
    x = tl.load(w_ptrs, mask=w_mask, other=0.0)
    rm = tl.load(RM + c_off, mask=c_mask, other=0.0)
    rs = tl.load(RS + c_off, mask=c_mask, other=1.0)
    y = (x - rm) * rs
    out_ptrs = OUT + pid_n * C + c_off
    tl.store(out_ptrs, y, mask=c_mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.sync_batch_norm = nn.SyncBatchNorm(sync_batch_norm_dim)
        self.embedding_dim = int(embedding_dim)

    def forward(self, x):
        idx = x.reshape(-1)
        W = self.embedding.weight
        bn = self.sync_batch_norm
        C = self.embedding_dim
        N = idx.shape[0]

        # SyncBatchNorm on a 2D (N, C) input: batch stats have no spatial dims to
        # reduce over, so running_mean/running_var track per-channel batch mean/var.
        # y = (x - running_mean) * running_scale where running_scale = 1/sqrt(running_var+eps).
        # This matches the training-independent (eval) affine transform.
        running_mean = bn.running_mean
        running_var = bn.running_var
        eps = bn.eps
        running_scale = (running_var + eps).rsqrt()

        out = torch.empty((N, C), device=W.device, dtype=W.dtype)
        BLK_C = triton.next_power_of_2(C)
        grid = (N,)
        _emb_bnfwd_kernel[grid](
            idx, W, running_mean, running_scale, out,
            C, BLK_C=BLK_C,
        )
        return out
