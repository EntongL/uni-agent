import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _tn_kernel(x_ptr, out_ptr, p,
               I, J, K,
               KBLK,
               TILE_K: tl.constexpr, BLOCK_I: tl.constexpr):
    pid_jk = tl.program_id(0)
    pid_j = pid_jk // KBLK
    pid_k = pid_jk % KBLK

    k_off = pid_k * TILE_K + tl.arange(0, TILE_K)
    k_mask = k_off < K
    xk = x_ptr + (pid_j * K + k_off)  # x[i,j,k] base, strides (J*K, K, 1)

    # Pass 1: sum of |x|^p over the FULL i dimension (dim=0 of transpose)
    s_acc = tl.zeros((TILE_K,), dtype=tl.float32)
    i = 0
    for _ in tl.range(0, I, BLOCK_I):
        i_off = i + tl.arange(0, BLOCK_I)
        imask = (i_off < I)[:, None]
        blk = tl.load(xk + i_off[:, None] * (J * K), mask=imask, other=0.0)
        av = tl.abs(blk.to(tl.float32))
        absp = tl.where(av > 0, tl.exp(tl.log(av) * p), 0.0)
        s_acc += tl.sum(absp, axis=0)
        i += BLOCK_I

    # norm = s_acc ** (1/p)
    norm = tl.exp2(tl.log2(s_acc) * (1.0 / p))
    norm = tl.where(norm > 0, norm, 1.0)
    inv = 1.0 / norm

    # Pass 2: normalize and store to out[j,i,k]
    i = 0
    for _ in tl.range(0, I, BLOCK_I):
        i_off = i + tl.arange(0, BLOCK_I)
        imask = (i_off < I)[:, None]
        blk = tl.load(xk + i_off[:, None] * (J * K), mask=imask, other=0.0)
        v = blk.to(tl.float32) * inv[None, :]
        dst = out_ptr + pid_j * (I * K) + i_off[:, None] * K + k_off[None, :]
        m2 = imask & k_mask[None, :]
        tl.store(dst, v, mask=m2)
        i += BLOCK_I


class ModelNew(nn.Module):
    def __init__(self, input_dim, p):
        super().__init__()
        self.input_dim = input_dim
        self.p = float(p)

    def forward(self, x):
        x = x.contiguous()
        I, J, K = x.shape
        out = torch.empty((J, I, K), device=x.device, dtype=x.dtype)
        TILE_K = 128
        KBLK = triton.cdiv(K, TILE_K)
        BLOCK_I = 8
        grid = (J * KBLK, 1)
        _tn_kernel[(grid,)](
            x, out, self.p, I, J, K,
            KBLK,
            TILE_K=TILE_K, BLOCK_I=BLOCK_I,
        )
        return out
