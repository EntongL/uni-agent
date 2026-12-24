import torch
import triton
import triton.language as tl


@triton.jit
def _smooth_l1_chunks_kernel(x_ptr, rand_ptr, out_ptr, chunk_len, batch_size, input_width, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    chunk_start = pid * chunk_len
    total = tl.zeros((), dtype=tl.float32)
    for i in range(0, batch_size, BLOCK):
        rows = i + tl.arange(0, BLOCK)
        mask = rows < batch_size
        row_base = rows * input_width + chunk_start
        for j in range(0, chunk_len, BLOCK):
            cols = j + tl.arange(0, BLOCK)
            col_mask = cols < chunk_len
            m2d = mask[:, None] & col_mask[None, :]
            x_val = tl.load(x_ptr + row_base[:, None] + cols[None, :], mask=m2d, other=0.)
            r_val = tl.load(rand_ptr + row_base[:, None] + cols[None, :], mask=m2d, other=0.)
            diff = x_val - r_val
            adiff = tl.abs(diff)
            loss = tl.where(adiff < 1.0, 0.5 * diff * diff, adiff - 0.5)
            total += tl.sum(loss)
    count = batch_size * chunk_len
    result = total / count
    tl.store(out_ptr + pid, result)


class ModelNew(torch.nn.Module):
    def __init__(self, split_size):
        super().__init__()
        self.split_size = split_size

    def forward(self, x):
        batch_size, input_size = x.shape
        num_chunks = input_size // self.split_size
        chunks = torch.split(x, self.split_size, dim=1)
        rands = [torch.rand_like(c) for c in chunks]
        rand_full = torch.cat(rands, dim=1).contiguous()
        x_contig = x.contiguous()
        out = torch.empty(num_chunks, dtype=x.dtype, device=x.device)
        _smooth_l1_chunks_kernel[(num_chunks,)](
            x_contig, rand_full, out, self.split_size, batch_size, input_size,
            BLOCK=128,
        )
        return out
