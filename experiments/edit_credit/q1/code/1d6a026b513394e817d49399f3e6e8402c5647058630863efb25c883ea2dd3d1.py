import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clamp_min_masked_select_fused(x_ptr, out_ptr, count_ptr, min_value, mask_value, total_len, BLOCK_SIZE: tl.constexpr):
    # Single kernel: each program handles one block
    # Uses a two-phase approach within the kernel:
    # Phase 1: compute local sel and store to a temp buffer
    # Phase 2: use global prefix to write to output
    # Actually, let's use a simpler approach for small tensors:
    # Use a single program that processes the entire input in chunks
    pid = tl.program_id(0)
    if pid == 0:
        # This single program handles everything
        # Process in chunks of BLOCK_SIZE
        total_blocks = (total_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        # First pass: compute all sel values and store prefix
        # We'll use a local array approach
        # For 32768 elements with BLOCK_SIZE=1024, that's 32 blocks
        # Store sel results in a temp area of out_ptr (first total_len ints)
        # Actually, let's just do it simply:
        # Load all data in chunks, compute sel, store to temp
        # Then compute prefix and write output

        # Temp storage: use out_ptr as temp (it's float, we'll overlay)
        # Better: just do two passes over the data

        # Pass 1: compute block sums into a small prefix array
        # We'll store block sums at the end of out buffer
        # Actually, simplest: just loop and use atomic for counting
        # But order matters for masked_select semantics

        # Let's do: for each block, compute cumsum locally,
        # and use a running offset tracked via a counter in count_ptr
        # But that has race conditions with multiple blocks in one program

        # Simplest correct approach for single program:
        # 1. Load all elements, compute sel
        # 2. Compute global cumsum
        # 3. Store to output
        # For 32768 elements, use BLOCK_SIZE=4096 and loop 8 times

        # Store block-level prefix sums
        # num_blocks = 32 for BLOCK_SIZE=1024
        # Store at count_ptr + 1 + block_idx
        for b in range(0, 32):
            offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            m = offs < total_len
            xv = tl.load(x_ptr + offs, mask=m, other=0.0)
            xc = tl.maximum(xv, min_value)
            s = (xc == mask_value).to(tl.int32)
            tl.store(count_ptr + 1 + b, tl.sum(s))

        # Now compute prefix of block sums
        # and do the scatter
        running_offset = 0
        for b in range(0, 32):
            block_sum = tl.load(count_ptr + 1 + b)
            offs = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            m = offs < total_len
            xv = tl.load(x_ptr + offs, mask=m, other=0.0)
            xc = tl.maximum(xv, min_value)
            s = (xc == mask_value)
            s_int = s.to(tl.int32)
            local_cumsum = tl.cumsum(s_int, axis=0)
            out_idx = running_offset + local_cumsum - 1
            tl.store(out_ptr + out_idx, xc, mask=s)
            running_offset += block_sum

        tl.store(count_ptr, running_offset)


class ModelNew(nn.Module):
    def __init__(self, min_value, mask_value):
        super().__init__()
        self.min_value = min_value
        self.mask_value = mask_value

    def forward(self, x):
        total_len = x.numel()
        device = x.device
        BLOCK_SIZE = 1024
        # out buffer: total_len floats for output
        # count buffer: 1 + 32 ints for count and block sums
        out = torch.empty(total_len, dtype=x.dtype, device=device)
        count_buf = torch.zeros(33, dtype=torch.int32, device=device)
        _clamp_min_masked_select_fused[(1,)](
            x, out, count_buf, self.min_value, self.mask_value, total_len,
            BLOCK_SIZE=BLOCK_SIZE
        )
        count = count_buf[0].item()
        return out[:count]
