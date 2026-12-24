import torch
import triton
import triton.language as tl


@triton.jit
def _argmax_sinc_kernel(X, Out, S1, S2, S3,
                        BLOCK_S3: tl.constexpr):
    pid = tl.program_id(0)
    base = X + pid * S1 * S2 * S3

    mval = tl.full((), float("-inf"), tl.float32)
    midx = tl.zeros((), tl.int32)

    for j in tl.range(S1):
        for k in tl.range(S2):
            for t in tl.range(0, S3, BLOCK_S3):
                offs = t + tl.arange(0, BLOCK_S3)
                mask = offs < S3
                vals = tl.load(base + j * S2 * S3 + k * S3 + offs, mask=mask, other=float("-inf"))
                v_max = tl.max(vals, axis=0)
                v_arg = tl.argmax(vals, axis=0)
                if v_max > mval:
                    mval = v_max
                    midx = j * S2 * S3 + k * S3 + v_arg

    mi = midx.to(tl.float32)
    out = tl.sin(mi * 3.141592653589793) / (mi * 3.141592653589793 + 1.0)
    tl.store(Out + pid, out)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        S0, S1, S2, S3 = x.shape
        x = x.contiguous()
        out = torch.empty((S0,), device=x.device, dtype=torch.float32)
        grid = (S0,)
        _argmax_sinc_kernel[grid](x, out, S1, S2, S3,
                                  BLOCK_S3=triton.next_power_of_2(S3))
        return out
