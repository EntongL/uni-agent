import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, NUM_OUT, K, K_STRIDE, BLOCK_OUT: tl.constexpr):
    # Elementwise kernel over the flattened tensor.
    # Layout: (A, K, C*D) with K = dim 1, K_STRIDE = K*C*D.
    # out[a,k,c] = mish(sum_{j<=k} x[a,j,c])
    pid = tl.program_id(0)
    for base in range(pid * BLOCK_OUT, NUM_OUT, tl.num_programs(0) * BLOCK_OUT):
        idx = base + tl.arange(0, BLOCK_OUT)
        a = idx // (K * K_STRIDE)          # outer index
        rem = idx % (K * K_STRIDE)
        k = rem // K_STRIDE                # position along dim 1
        cd = rem % K_STRIDE                # inner (c*d) index
        start = (a * K * K_STRIDE) + cd
        acc = tl.zeros([BLOCK_OUT], dtype=tl.float32)
        for j in range(0, K):
            v = tl.load(X + start + j * K_STRIDE).to(tl.float32)
            acc += tl.where(j <= k, v, 0.0)
        s = acc
        t = s * tl.sigmoid(s)
        tl.store(Out + idx, t.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        K = x.shape[1]
        K_STRIDE = x.stride(1)
        NUM_OUT = x.numel()
        BLOCK_OUT = 1024
        grid = 256
        _cumsum_mish_kernel[(grid,)](x, out, NUM_OUT, K, K_STRIDE, BLOCK_OUT=BLOCK_OUT)
        return out
