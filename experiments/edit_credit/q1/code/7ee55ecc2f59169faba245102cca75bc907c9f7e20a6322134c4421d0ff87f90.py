import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _argsort_dim1_kernel(x_ptr, out_ptr, batch_size, height, width,
                          BLOCK_HW: tl.constexpr):
    # Each program handles one batch element and a tile of (height, width)
    # For each (h, w) position, we have 3 values along dim=1
    # We need to argsort those 3 values and store the indices
    b = tl.program_id(0)
    hw_id = tl.program_id(1)

    # Total hw elements = height * width
    # Each program handles BLOCK_HW consecutive hw elements
    hw_start = hw_id * BLOCK_HW
    hw_end = tl.minimum(hw_start + BLOCK_HW, height * width)

    for hw_idx in range(hw_start, hw_end, 1):
        h = hw_idx // width
        w = hw_idx % width

        # Load 3 values along dim=1
        # x shape: (batch, 3, height, width)
        # index: x[b, i, h, w] = x_ptr[(b * 3 + i) * height * width + h * width + w]
        base = (b * 3) * height * width + h * width + w
        v0 = tl.load(x_ptr + base + 0 * height * width)
        v1 = tl.load(x_ptr + base + 1 * height * width)
        v2 = tl.load(x_ptr + base + 2 * height * width)

        # Argsort of 3 elements: find permutation of [0,1,2] that sorts values
        # Determine sorted order
        # Compare pairs to determine ranking
        # rank[i] = number of elements strictly less than x[i] + tie-breaking by index

        # For stable argsort (like torch), ties are broken by original index
        # v0 < v1 means 0 comes before 1
        lt01 = v0 < v1
        lt02 = v0 < v2
        lt12 = v1 < v2

        # rank of each element (0 = smallest)
        # rank0 = (v1 < v0) + (v2 < v0)  ... but need stable tie-breaking
        # For stability: element i has rank = count of j where (v[j] < v[i]) or (v[j] == v[i] and j < i)

        # rank0: elements less than v0, or equal and index < 0 (none)
        rank0 = tl.where(v1 < v0, 1, 0) + tl.where(v2 < v0, 1, 0)
        # rank1: elements less than v1, or equal and index < 1
        rank1 = tl.where(v0 < v1, 1, 0) + tl.where(v0 == v1, 1, 0) + tl.where(v2 < v1, 1, 0)
        # rank2: elements less than v2, or equal and index < 2
        rank2 = tl.where(v0 < v2, 1, 0) + tl.where(v0 == v2, 1, 0) + \
                tl.where(v1 < v2, 1, 0) + tl.where(v1 == v2, 1, 0)

        # Now we need: for each rank position r (0,1,2), which original index has that rank
        # out[base + r * hw_stride] = index of element with rank r
        # Output is flattened: out[b * 3 * hw + r * hw + hw_idx]
        # where hw = height * width
        hw_total = height * width
        out_base = (b * 3) * hw_total + hw_idx

        # Store: out[rank_position] = original_index
        # If rank0 == 0, then element 0 goes to position 0
        tl.store(out_ptr + out_base + 0 * hw_total, tl.where(rank0 == 0, 0, tl.where(rank1 == 0, 1, 2)).to(tl.int64))
        tl.store(out_ptr + out_base + 1 * hw_total, tl.where(rank0 == 1, 0, tl.where(rank1 == 1, 1, 2)).to(tl.int64))
        tl.store(out_ptr + out_base + 2 * hw_total, tl.where(rank0 == 2, 0, tl.where(rank1 == 2, 1, 2)).to(tl.int64))


class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        x = x.contiguous()
        batch_size = x.shape[0]
        num_features = x.shape[1]
        height = x.shape[2]
        width = x.shape[3]
        out = torch.empty(x.shape, dtype=torch.int64, device=x.device)

        BLOCK_HW = 256
        hw_total = height * width
        num_hw_blocks = (hw_total + BLOCK_HW - 1) // BLOCK_HW

        _argsort_dim1_kernel[(batch_size, num_hw_blocks)](
            x, out, batch_size, height, width,
            BLOCK_HW=BLOCK_HW,
        )

        return out.flatten()
