import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, NUM_OUT, CD, K, BLOCK_OUT: tl.constexpr):
    # X / Out are contiguous tensors of NUM_OUT elements with logical layout
    # (A, K, CD) where K is the cumsum axis (dim 1) and CD = C*D (flattened inner).
    # out[a, k, cd] = mish(sum_{j<=k} x[a, j, cd])
    # Fixed grid of 256 programs; each loops tiles with tl.num_programs(0).
    pid = tl.program_id(0)
    for base in range(pid * BLOCK_OUT, NUM_OUT, tl.num_programs(0) * BLOCK_OUT):
        idx = base + tl.arange(0, BLOCK_OUT)
        idx_mask = idx < NUM_OUT
        a = idx // (K * CD)
        rem = idx % (K * CD)
        k = rem // CD
        cd = rem % CD
        row_start = a * K * CD + cd
        acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
        for j in range(0, K):
            v = tl.load(X + row_start + j * CD, mask=idx_mask, other=0.0).to(tl.float32)
            acc += tl.where(j <= k, v, 0.0)
        t = acc * tl.sigmoid(acc)
        tl.store(Out + idx, t.to(Out.dtype.element_ty), mask=idx_mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        A, K = x.shape[0], x.shape[1]
        CD = x.numel() // (A * K)
        xflat = x.reshape(-1)
        outflat = torch.empty_like(xflat)
        NUM_OUT = x.numel()
        BLOCK_OUT = 1024
        grid = (256,)
        _cumsum_mish_kernel[grid](xflat, outflat, NUM_OUT, CD, K, BLOCK_OUT=BLOCK_OUT)
        return outflat.reshape(x.shape)
