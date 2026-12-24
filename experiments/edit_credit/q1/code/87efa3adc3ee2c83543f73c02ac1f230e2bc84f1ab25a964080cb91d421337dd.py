import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _cosre_lu6_kernel(
    X1, X2, OUT,
    N0, K, N2, N3,          # input shape (N0, K, N2, N3), output (N0, N2, N3)
    OUT_STRIDE_B, OUT_STRIDE_I, OUT_STRIDE_J,
    X1_STRIDE_B, X1_STRIDE_K, X1_STRIDE_I, X1_STRIDE_J,
    X2_STRIDE_B, X2_STRIDE_K, X2_STRIDE_I, X2_STRIDE_J,
    BLOCK_OUT: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid0 = tl.program_id(0)
    # grid = cdiv(total_out, BLOCK_OUT); each program handles one contiguous output tile.
    out_base = pid0 * BLOCK_OUT
    offs_out = out_base + tl.arange(0, BLOCK_OUT)

    total_out = N0 * N2 * N3
    mask_o = offs_out < total_out

    # decompose flat output index (layout (b, i, j), j fastest) into (b, i, j)
    j = offs_out % N3
    tmp = offs_out // N3
    i = tmp % N2
    b = tmp // N2

    acc_dot = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    acc_n1 = tl.zeros((BLOCK_OUT,), dtype=tl.float32)
    acc_n2 = tl.zeros((BLOCK_OUT,), dtype=tl.float32)

    for k0 in tl.range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        mask_k = kk < K
        b2 = b[:, None]
        i2 = i[:, None]
        j2 = j[:, None]
        k2 = kk[None, :]
        off1 = (b2 * X1_STRIDE_B + k2 * X1_STRIDE_K + i2 * X1_STRIDE_I + j2 * X1_STRIDE_J)
        off2 = (b2 * X2_STRIDE_B + k2 * X2_STRIDE_K + i2 * X2_STRIDE_I + j2 * X2_STRIDE_J)
        m2d = (mask_o[:, None]) & (mask_k[None, :])
        xf1 = tl.load(X1 + off1, mask=m2d, other=0.0).to(tl.float32)
        xf2 = tl.load(X2 + off2, mask=m2d, other=0.0).to(tl.float32)
        acc_dot += tl.sum(xf1 * xf2, 1)
        acc_n1 += tl.sum(xf1 * xf1, 1)
        acc_n2 += tl.sum(xf2 * xf2, 1)

    denom = tl.sqrt(acc_n1) * tl.sqrt(acc_n2)
    denom = tl.where(denom == 0.0, 1.0, denom)
    sim = acc_dot / denom
    sim = tl.minimum(tl.maximum(sim, 0.0), 6.0)

    out_off = b * OUT_STRIDE_B + i * OUT_STRIDE_I + j * OUT_STRIDE_J
    tl.store(OUT + out_off, sim.to(OUT.dtype.element_ty), mask=mask_o)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x1, x2):
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        N0, K, N2, N3 = x1.shape
        out = torch.empty((N0, N2, N3), device=x1.device, dtype=x1.dtype)

        total_out = N0 * N2 * N3
        BLOCK_OUT = 256
        BLOCK_K = max(1, triton.next_power_of_2(K))
        grid = (triton.cdiv(total_out, BLOCK_OUT),)

        _cosre_lu6_kernel[grid](
            x1, x2, out,
            N0, K, N2, N3,
            N2 * N3, N3, 1,
            K * N2 * N3, N2 * N3, N3, 1,
            K * N2 * N3, N2 * N3, N3, 1,
            BLOCK_OUT=BLOCK_OUT, BLOCK_K=BLOCK_K,
        )
        return out
