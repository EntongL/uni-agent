import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(x_ptr, out_ptr, features, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < features
    vals = tl.load(x_ptr + row * features + cols, mask=mask, other=-float('inf'))
    m = tl.max(vals, axis=0)
    # logsumexp = m + log(sum(exp(vals - m)))
    sumexp = tl.sum(tl.exp(vals - m), axis=0)
    lse = m + tl.log(sumexp)
    inf_val = float('inf')
    result = (lse == inf_val) | (lse == -inf_val)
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
