import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < features
    x = tl.load(x_ptr + row * features + cols, mask=mask, other=-float('inf'))
    m = tl.max(x)
    # logsumexp = m + log(sum(exp(x - m)))
    lse = m + tl.log(tl.sum(tl.exp(x - m)))
    result = (lse == float('inf')) | (lse == -float('inf'))
    tl.store(out_ptr + row, result)


class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = x.contiguous()
        batch_size, features = x.shape
        out = torch.empty(batch_size, dtype=torch.bool, device=x.device)
        BLOCK = triton.next_power_of_2(features)
        _logsumexp_isinf_kernel[(batch_size,)](x, out, features, BLOCK=BLOCK)
        return out
