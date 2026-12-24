import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < features
    x = tl.load(x_ptr + row * features + offs, mask=mask, other=float('-inf'))
    m = tl.max(x, axis=0)
    # logsumexp = m + log(sum(exp(x - m)))
    sum_exp = tl.sum(tl.exp(x - m), axis=0)
    lse = m + tl.log(sum_exp)
    result = tl.isinf(lse)
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        batch_size, features = x.shape
        out = torch.empty(batch_size, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(features)
        _logsumexp_isinf_kernel[(batch_size,)](x, out, features, BLOCK=BLOCK)
        return out
