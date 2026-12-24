import torch
import torch.nn as nn
import triton
import triton.language as tl


# Reference:
#   x_t = x.transpose(0, 1)          # x (I,J,K) -> x_t (J,I,K), x_t[j,i,k] = x[i,j,k]
#   out = F.normalize(x_t, p, dim=0) # reduce over dim=0 = J axis
#   out[j,i,k] = x[i,j,k] / ( sum_j |x[i,j,k]|^p )^(1/p)
# So the reduction is over j, grouping by (i, k).
# x[i,j,k] address = i*(J*K) + j*K + k
# out[j,i,k] address = j*(I*K) + i*K + k


@triton.jit
def _tn_kernel(x_ptr, out_ptr, p,
               I, J, K,
               IBLK,
               TILE_K: tl.constexpr, BLOCK_J: tl.constexpr):
    pid_ik = tl.program_id(0)
    pid_i = pid_ik // IBLK
    pid_k = pid_ik % IBLK

    k_off = pid_k * TILE_K + tl.arange(0, TILE_K)
    k_mask = k_off < K
    # x[i, j, k] base for fixed i,k: address = pid_i*(J*K) + j*K + k
    xk = x_ptr + (pid_i * (J * K) + k_off)

    # Pass 1: sum of |x|^p over the FULL j dimension
    s_acc = tl.zeros((TILE_K,), dtype=tl.float32)
    j = 0
    for _ in tl.range(0, J, BLOCK_J):
        j_off = j + tl.arange(0, BLOCK_J)
        jmask = (j_off < J)[:, None]
        blk = tl.load(xk + j_off[:, None] * K, mask=jmask, other=0.0)
        av = tl.abs(blk.to(tl.float32))
        absp = tl.where(av > 0, tl.exp(tl.log(av) * p), 0.0)
        s_acc += tl.sum(absp, axis=0)
        j += BLOCK_J

    # norm = s_acc ** (1/p)
    norm = tl.exp2(tl.log2(s_acc) * (1.0 / p))
    norm = tl.where(norm > 0, norm, 1.0)
    inv = 1.0 / norm

    # Pass 2: normalize and store to out[j,i,k]
    j = 0
    for _ in tl.range(0, J, BLOCK_J):
        j_off = j + tl.arange(0, BLOCK_J)
        jmask = (j_off < J)[:, None]
        blk = tl.load(xk + j_off[:, None] * K, mask=jmask, other=0.0)
        v = blk.to(tl.float32) * inv[None, :]
        # out[j,i,k] address = j*(I*K) + i*K + k
        dst = out_ptr + j_off[:, None] * (I * K) + pid_i * K + k_off[None, :]
        m2 = jmask & k_mask[None, :]
        tl.store(dst, v, mask=m2)
        j += BLOCK_J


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
        IBLK = triton.cdiv(K, TILE_K)
        BLOCK_J = 8
        total = I * IBLK
        _tn_kernel[(total,)](
            x, out, self.p, I, J, K,
            IBLK,
            TILE_K=TILE_K, BLOCK_J=BLOCK_J,
        )
        return out
