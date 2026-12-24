import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, NUM_OUT, K_STRIDE, BLOCK_K: tl.constexpr, BLOCK_OUT: tl.constexpr):
    # cumsum along dim=1 (size BLOCK_K, stride K_STRIDE) for a contiguous tensor.
    pid = tl.program_id(0)
    for base in range(pid * BLOCK_OUT, NUM_OUT, tl.num_programs(0) * BLOCK_OUT):
        for j in tl.static_range(BLOCK_OUT):
            idx = base + j
            offs_k = tl.arange(0, BLOCK_K)
            ptr = X + (idx + offs_k) * K_STRIDE
            x = tl.load(ptr).to(tl.float32)
            s = tl.cumsum(x, axis=0)
            t = s * tl.sigmoid(s)
            tl.store(Out + (idx + offs_k) * K_STRIDE, t.to(Out.dtype.element_ty))


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        K = x.shape[1]
        K_STRIDE = x.stride(1)
        NUM_OUT = x.numel() // K
        BLOCK_OUT = 8
        grid = 256
        _cumsum_mish_kernel[(grid,)](x, out, NUM_OUT, K_STRIDE, BLOCK_K=K, BLOCK_OUT=BLOCK_OUT)
        return out
