import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _full_kernel(
    x_ptr, weight_ptr, conv_bias_ptr, extra_bias_ptr, out_ptr,
    in_channels, out_channels, in_len, pool_len, kernel_size,
):
    pid = tl.program_id(0)
    b = pid // out_channels
    oc = pid % out_channels
    out_len = pool_len - kernel_size + 1

    for o in range(out_len):
        acc = 0.0
        for ic in range(in_channels):
            for k in range(kernel_size):
                idx = o + k
                # floor-division pool boundaries
                pstart = idx * in_len // pool_len
                pend = (idx + 1) * in_len // pool_len
                psum = 0.0
                for s in range(pstart,
Now let me run the evaluation:

<tool_call>
<function=Bash>
<parameter=command>
python3 /workspace/var/runs/qwen38-27b-cudallm-formal-h2/episodes/cudallm_level3_AdaptiveAvgPool1d_Conv1d-1de79101d7f947bea3e9afea82972a32/kernelgym_final_client.py --url http://10.1.30.41:29001 --reference /workspace/var/runs/qwen38-27b-cudallm-formal-h2/episodes/cudallm_level3_AdaptiveAvgPool1d_Conv1d-1de79101d7f947bea3e9afea82972a32/reference.py --kernel /workspace/var/runs/qwen38-27b-cudallm-formal-h2/episodes/cudallm_level3_AdaptiveAvgPool1d_Conv1d-1de79101d7f947bea3e9afea82972a32/output/kernel_code.py --output /workspace/var/runs/qwen38-27b-cudallm-formal-h2/episodes/cudallm_level3_AdaptiveAvgPool1d_Conv1d-1de79101d7f947bea3e9afea82972a32/output/agent-eval/attempt-0.json --entry-point Model --backend triton --toolkit sandbox_v3 --correctness-trials 5 --performance-trials 15 --timeout 900 --poll-interval 2 --summary 2>&1