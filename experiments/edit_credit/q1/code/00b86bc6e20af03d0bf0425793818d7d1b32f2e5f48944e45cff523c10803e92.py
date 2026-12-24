import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, K, NUM_OUT, K_STRIDE, BLOCK_OUT: tl.constexpr):
    # X is contiguous. cumsum is along dim=1 (size K) which has stride K_STRIDE.
    # There are NUM_OUT independent K-vectors, each starting at a multiple of
    # K_STRIDE and spaced by K_STRIDE.
    pid = tl.program_id(0)
    for base in range(pid, NUM_OUT, tl.num_programs(0)):
        offs_k = tl.arange(0, BLOCK_OUT)
        mask = offs_k < K
        ptr = X + base * K_STRIDE + offs_k * K_STRIDE
        x = tl.load(ptr, mask=mask, other=0.0).to(tl.float32)
        s = tl.cumsum(x, axis=0)
        t = s * tl.sigmoid(s)
        optr = Out + base * K_STRIDE + offs_k * K_STRIDE
        tl.store(optr, t.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        K = x.shape[1]
        K_STRIDE = x.stride(1)
        NUM_OUT = x.numel() // K
        BLOCK_OUT = 32
        grid = 256
        _cumsum_mish_kernel[(grid,)](x, out, K, NUM_OUT, K_STRIDE, BLOCK_OUT=BLOCK_OUT)
        return out
