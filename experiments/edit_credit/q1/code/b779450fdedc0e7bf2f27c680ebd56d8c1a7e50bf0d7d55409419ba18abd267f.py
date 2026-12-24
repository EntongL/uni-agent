import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _glu_sigmoid_kernel(
    X,            # pointer to input tensor, shape (M, 2*K)
    OUT,          # pointer to output tensor, shape (M, K)
    M,            # number of rows
    K,            # half width (last dim of out = K, input last dim = 2*K)
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    blk_k = tl.arange(0, BLOCK_K)
    mask_k = blk_k < K

    base = row * (2 * K)
    # left half: gate = sigmoid(x[..., :K])
    off_l = base + blk_k
    x_l = tl.load(X + off_l, mask=mask_k, other=0.0)
    # right half: sig = sigmoid(x[..., K:])
    off_r = base + K + blk_k
    x_r = tl.load(X + off_r, mask=mask_k, other=0.0)

    xs_l = tl.sigmoid(x_l)
    xs_r = tl.sigmoid(x_r)
    # GLU: gate * sigmoid(rest) where gate/xs already sigmoid-applied once upstream
    res = xs_l * tl.sigmoid(xs_r)

    tl.store(OUT + row * K + blk_k, res, mask=mask_k)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        shape = x.shape
        K = shape[-1] // 2
        # flatten leading dims into M rows of width 2*K
        M = 1
        for d in shape[:-1]:
            M *= d
        x2 = x.reshape(M, 2 * K)
        out = torch.empty((M, K), device=x.device, dtype=x.dtype)

        BLOCK_K = triton.next_power_of_2(K)
        _glu_sigmoid_kernel[(M,)](x2, out, M, K, BLOCK_K=BLOCK_K)

        out = out.reshape(*shape[:-1], K)
        return out
