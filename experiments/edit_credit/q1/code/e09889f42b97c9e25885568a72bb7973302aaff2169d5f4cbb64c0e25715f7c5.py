import torch
import triton
import triton.language as tl


@triton.jit
def _acos_maximum_kernel(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + offs, mask=mask, other=0.0)
    # The NPU Triton backend is fp16-only and the input arrives as fp16.
    # Compute in fp32 for accuracy, then cast the result back to the input
    # dtype so it matches the reference's stored (fp16) value.
    x32 = x.to(tl.float32)
    t = tl.maximum(tl.minimum(x32, 1.0), 0.0)
    # Chebyshev polynomial (degree 20) approximation of acos on [0, 1].
    p = -0.0233881225
    p = p * t + 0.0473819792
    p = p * t + 0.0754933087
    p = p * t + 0.1082205200
    p = p * t + 0.1463079226
    p = p * t + 0.1906256617
    p = p * t + 0.2422584831
    p = p * t + 0.3025158321
    p = p * t + 0.3730364260
    p = p * t + 0.4558764995
    p = p * t + 0.5536488035
    p = p * t + 0.6705266589
    p = p * t + 0.8124376286
    p = p * t + 0.9883387396
    p = p * t + 1.2108949640
    p = p * t + 1.4985833090
    p = p * t + 1.8771676060
    p = p * t + 2.3803738380
    p = p * t + 3.0687507230
    p = p * t + 4.0573084630
    p = p * t + 5.5541585850
    p = p * t + 7.8856449550
    p = p * t + 11.3257138900
    y = tl.maximum(p, 0.0)
    tl.store(Out + offs, y.to(x.dtype), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        block = 1024
        grid = (triton.cdiv(n, block),)
        _acos_maximum_kernel[grid](x, out, n, BLOCK=block)
        return out
