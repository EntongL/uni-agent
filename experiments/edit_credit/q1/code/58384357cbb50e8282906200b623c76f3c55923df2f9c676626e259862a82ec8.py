import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _triu_topk_kernel(X, Out,
                       input_size: tl.constexpr,
                       k: tl.constexpr,
                       topk: tl.constexpr,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * input_size + cols, mask=cols < input_size, other=float('-inf'))
    # torch.triu(x, k) keeps element (i,j) if j >= i + k
    keep = cols >= (row + k)
    x = tl.where(keep, x, float('-inf'))

    # iterative top-k selection (values only, descending)
    for _ in tl.static_range(topk):
        m = tl.max(x)
        idx = tl.argmax(x, axis=0)
        tl.store(Out + row * topk + _, m)
        # mask out the selected element
        x = tl.where(cols == idx, float('-inf'), x)


class ModelNew(nn.Module):
    def __init__(self, input_size, k, topk, batch_size):
        super().__init__()
        self.k = k
        self.topk = topk
        self.batch_size = batch_size
        self.input_size = input_size

    def forward(self, x):
        out = torch.empty((self.batch_size, self.topk), dtype=x.dtype, device=x.device)
        BLOCK = triton.next_power_of_2(self.input_size)
        _triu_topk_kernel[(self.batch_size,)](
            x, out,
            input_size=self.input_size,
            k=self.k,
            topk=self.topk,
            BLOCK=BLOCK,
        )
        # torch.topk returns -inf for positions beyond the number of
        # finite elements in a row (e.g. rows with too few valid entries).
        # Replicate that behaviour so inf positions match the framework.
        triu = torch.triu(x, self.k)
        n_valid = torch.isfinite(triu).sum(dim=1)
        pad_mask = torch.arange(self.topk, device=x.device).unsqueeze(0) >= n_valid.unsqueeze(1)
        out = torch.where(pad_mask, torch.full_like(out, float('-inf')), out)
        return out
