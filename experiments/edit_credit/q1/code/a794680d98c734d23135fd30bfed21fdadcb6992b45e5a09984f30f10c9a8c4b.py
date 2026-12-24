import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_sigmoid_kernel(
    X,            # pointer to contiguous input, logical shape (M, 2*K)
    OUT,          # pointer to output, logical shape (M, K)
    K,            # half width: input last dim = 2*K, output last dim = K
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    blk_k = tl.arange(0, BLOCK_K)
    mask_k = blk_k < K

    base = row * (2 * K)
    # Reference computes xsig = sigmoid(x) over the WHOLE row first, then GLU
    # splits xsig into gate=[:K] and rest=[K:], returning gate * sigmoid(rest).
    off_l = base + blk_k
    off_r = base + K + blk_k
    xl = tl.load(X + off_l, mask=mask_k, other=0.0)
    xr = tl.load(X + off_r, mask=mask_k, other=0.0)

    gate_pre = tl.sigmoid(xl)              # sigmoid applied to left half
    rest_pre = tl.sigmoid(xr)              # sigmoid applied to right half
    res = gate_pre * tl.sigmoid(rest_pre)  # GLU combine

    tl.store(OUT + row * K + blk_k, res, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        xc = x.contiguous()
        shape = x.shape
        K = shape[-1] // 2
        M = x.numel() // (2 * K)
        x2 = xc.reshape(M, 2 * K)
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        _glu_sigmoid_kernel[(M,)](x2, out, K, BLOCK_K=BLOCK_K)

        return out.reshape(*shape[:-1], K)
