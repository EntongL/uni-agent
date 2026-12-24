import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flatten_cosine_kernel(x1, x2, C, BLOCK_SIZE: tl.constexpr):
    # x1/x2 are (R, C) rows produced by torch.nn.Flatten; per-row cosine sim
    # is the torch cosine_similarity(x1, x2, dim=1) that the reference applies
    # after flatten. One fixed-size grid of programs covers all R rows, looping
    # tiles over the C vector dim.
    rows = tl.num_programs(0)
    r = tl.program_id(0)
    sim = torch.empty(rows, dtype=x1.dtype, device=x1.device)
    for row in tl.range(r, rows, tl.num_programs(0)):
        row1 = x1[row]
        row2 = x2[row]
        sim[row] = torch.sqrt(torch.sum(row1 * row1)) * torch.sqrt(torch.sum(row2 * row2))
        sim[row] = torch.where(sim[row] > 0, sim[row], torch.ones((), dtype=x1.dtype, device=x1.device))
        sim[row] = torch.sum(row1 * row2) / sim[row]
    return sim


class ModelNew(nn.Module):
    def __init__(self, flatten_start_dim, flatten_end_dim):
        super().__init__()
        self.flatten_start_dim = flatten_start_dim
        self.flatten_end_dim = flatten_end_dim

    def forward(self, x1, x2):
        x1f = F.flatten(x1, start_dim=self.flatten_start_dim, end_dim=self.flatten_end_dim)
        x2f = F.flatten(x2, start_dim=self.flatten_start_dim, end_dim=self.flatten_end_dim)
        R = x1f.shape[0]
        C = x1f.shape[-1]
        return _flatten_cosine_kernel[(256,)](x1f, x2f, C, BLOCK_SIZE=1024)
