import torch
import triton
import triton.language as tl


@triton.jit
def _logsumexp_isinf_kernel(X, Out, NFEAT, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = X + row * NFEAT
    total = 0.0
    mx = float('-inf')
    for i in range(0, NFEAT, BLOCK):
        offs = i + tl.arange(0, BLOCK)
        mask = offs < NFEAT
        vals = tl.load(base + offs, mask=mask, other=float('-inf'))
        m_new = tl.maximum(mx, tl.max(vals))
        total = total * tl.exp(mx - m_new) + tl.sum(tl.exp(vals - m_new))
        mx = m_new
    result = mx + tl.log(total)
    tl.store(Out + row, (result == float('inf')) | (result == float('-inf')))


class ModelNew(torch.nn.Module):
    def forward(self, x):
        batch_size, features = x.shape
        out = torch.empty(batch_size, dtype=torch.bool, device=x.device)
        _logsumexp_isinf_kernel[(batch_size,)](x, out, features, BLOCK=256)
        return out
