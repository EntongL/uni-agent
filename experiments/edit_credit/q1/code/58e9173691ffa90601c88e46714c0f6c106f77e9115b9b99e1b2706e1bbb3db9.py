import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _mean_d1_mul_kernel(x_ptr, out_ptr, scalar_ptr,
                        CD, K,
                        BLOCK_K: tl.constexpr):
    """x: [B, F, C, D] contiguous; out: [B, 1, C, D] = mean over F (dim1) * scalar.

    Each program handles one (b, tile-of-CD). CD = C*D flattened.
    """
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)

    offs_k = pid_t * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < CD

    base = pid_b * K * CD
    acc = tl.zeros((BLOCK_K,), dtype=x_ptr.dtype.element_ty)
    for f in tl.range(0, K):
        v = tl.load(x_ptr + base + f * CD + offs_k, mask=k_mask, other=0.0)
        acc += v

    inv = tl.where(k_mask, 1.0 / K, 0.0)
    res = acc * inv
    sc = tl.load(scalar_ptr)
    res = res * sc

    out_off = pid_b * CD + offs_k
    tl.store(out_ptr + out_off, res, mask=k_mask)


class ModelNew(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.scalar_tensor = torch.scalar_tensor(1.0)

    def forward(self, x):
        x = x.contiguous()
        B, F, C, D = x.shape
        CD = C * D
        out = torch.empty((B, 1, C, D), device=x.device, dtype=x.dtype)

        # block size: power of two, prefer tiling CD; keep <= 4096 for regs
        BLOCK_K = 1
        while BLOCK_K < CD and BLOCK_K < 4096:
            BLOCK_K *= 2
        # if CD not multiple of BLOCK_K we still mask; ensure at least 1
        if CD % BLOCK_K != 0:
            # find a power-of-two divisor relationship not required; masking handles it
            pass
        tiles = triton.cdiv(CD, BLOCK_K)
        grid = (B, tiles)
        _mean_d1_mul_kernel[grid](x, out, self.scalar_tensor,
                                  CD, F, BLOCK_K=BLOCK_K)
        return out
