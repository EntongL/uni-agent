import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _gt_threshold_kernel(
    src_ptr, out_ptr, total,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    stride = nprog * BLOCK
    for off in range(pid * BLOCK, total, stride):
        cols = off + tl.arange(0, BLOCK)
        mask = cols < total
        vals = tl.load(src_ptr + cols, mask=mask)
        res = vals > 0.5
        tl.store(out_ptr + cols, res, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim, padding_idx=padding_idx)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gathered = self.embedding(x)
        out = torch.empty(gathered.shape, dtype=torch.bool, device=gathered.device)
        total = gathered.numel()
        BLOCK = 8192
        grid = (256,)
        _gt_threshold_kernel[grid](
            gathered, out, total,
            BLOCK=BLOCK,
        )
        return out
