import torch
import triton
import triton.language as tl


@triton.jit
def _cumsum_mish_kernel(X, Out, N, C, stride_n, stride_c, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    b = pid // C
    c = pid % C
    base = X + b * stride_n + c * stride_c
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        mask = idx < N
        x = tl.load(base + idx, mask=mask, other=0.0).to(tl.float32)
        acc += x
        out = acc * tl.sigmoid(acc)
        tl.store(Out + b * stride_n + c * stride_c + idx,
                 out.to(Out.dtype.element_ty), mask=mask)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = torch.empty_like(x)
        N, C = x.shape[-2], x.shape[-1]
        batch = x.numel() // (N * C)
        grid = (batch * C,)
        _cumsum_mish_kernel[grid](
            x, out, N, C, x.stride(-2), x.stride(-1), BLOCK=1024
        )
        return out
