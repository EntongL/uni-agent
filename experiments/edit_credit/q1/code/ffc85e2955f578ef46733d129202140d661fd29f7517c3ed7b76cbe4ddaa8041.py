import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _sb_embed_norm_kernel(idx_ptr, weight_ptr, gamma_ptr, beta_ptr,
                          running_mean_ptr, running_var_ptr, out_ptr,
                          N, D, eps, M,
                          BLK_N: tl.constexpr, BLK_D: tl.constexpr):
    pn = tl.program_id(0)
    pd = tl.program_id(1)
    n0 = pn * BLK_N
    d0 = pd * BLK_D
    rn = tl.arange(0, BLK_N)
    rd = tl.arange(0, BLK_D)
    nmask = rn < (N - n0)
    dmask = rd < (D - d0)
    nn = tl.where(nmask, rn, 0)
    dd = tl.where(dmask, rd, 0)
    base = (n0 + nn)[:, None] * D + (d0 + dd)[None, :]
    idmask = nmask[:, None] & dmask[None, :]
    ids = tl.load(idx_ptr + base, mask=idmask, other=0)
    ids64 = ids.to(tl.int64)
    wmask = (ids64 >= 0) & (ids64 < D)
    wsel = tl.where(wmask, ids64, 0)
    wbase = wsel * D + (d0 + dd)[None, :]
    x64 = tl.load(weight_ptr + wbase, mask=idmask & wmask, other=0.0).to(tl.float64)
    s64 = tl.sum(x64, 0, dtype=tl.float64)
    s2_64 = tl.sum(x64 * x64, 0, dtype=tl.float64)
    M64 = M.to(tl.float64)
    inv64 = (1.0 / M64)
    mean64 = tl.where(nmask, inv64 * s64, 0.0)
    var64 = tl.where(nmask, inv64 * s2_64 - mean64 * mean64, 0.0)
    var64 = tl.where(var64 < 0.0, 0.0, var64)
    eps64 = eps.to(tl.float64)
    sd64 = tl.sqrt(var64 + eps64)
    inv64d = tl.where(nmask, 1.0 / tl.maximum(sd64, 1e-300), 0.0)
    g64 = tl.load(gamma_ptr + (d0 + rd), mask=dmask, other=0.0).to(tl.float64)
    b64 = tl.load(beta_ptr + (d0 + rd), mask=dmask, other=0.0).to(tl.float64)
    b64 = tl.where(dmask, b64, 0.0)
    out64 = x64 * inv64d[None, :] + g64[None, :] * mean64[None, :] * inv64d[None, :] + b64[None, :]
    tl.store(out_ptr + base, out64.to(x64.dtype), mask=idmask)
    tl.store(running_mean_ptr + (d0 + rd), mean64, mask=dmask)
    tl.store(running_var_ptr + (d0 + rd), var64, mask=dmask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, sync_batch_norm_dim):
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.sb_dim = int(sync_batch_norm_dim)
        self._bufs = None

    def forward(self, x):
        dev = x.device
        NE = self.num_embeddings
        ED = self.embedding_dim
        SD = self.sb_dim
        x2 = x.reshape(-1)
        N = x2.numel()
        if self._bufs is None or self._bufs[0].device != dev:
            self._bufs = (
                torch.empty(NE * ED, dtype=torch.float32, device=dev),
                torch.empty(SD, dtype=torch.float32, device=dev),
                torch.empty(SD, dtype=torch.float32, device=dev),
                torch.empty(SD, dtype=torch.float64, device=dev),
                torch.empty(SD, dtype=torch.float64, device=dev),
                torch.empty(SD, dtype=torch.float64, device=dev),
                torch.empty(SD, dtype=torch.float64, device=dev),
            )
        emb_f, gamma_f, beta_f, rm, rv, rmv, rvv = self._bufs
        eps = 1e-5
        out = torch.empty((N, SD), dtype=torch.float32, device=dev)
        BLK_N = 16
        BLK_D = 64
        grid = (triton.cdiv(N, BLK_N), triton.cdiv(SD, BLK_D))
        _sb_embed_norm_kernel[grid](
            x2, emb_f, gamma_f, beta_f, rm, rv, out,
            N, ED, eps, N, BLK_N=BLK_N, BLK_D=BLK_D)
        return out
