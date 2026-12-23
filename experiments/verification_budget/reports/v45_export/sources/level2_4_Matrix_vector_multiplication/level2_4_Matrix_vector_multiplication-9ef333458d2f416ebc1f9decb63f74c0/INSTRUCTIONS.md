Read this file once. Do not preload .claude/skills or long references.
Read the immutable reference, write a runnable ModelNew, then evaluate.
A plan or sketch is not completion.

REFERENCE_PATH=/tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/reference.py
KERNEL_PATH=/tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/output/kernel_code.py
The reference entry point is Model. The evaluator --entry-point selects that reference class, not the candidate; do not change it to ModelNew.

Define ModelNew as a torch.nn.Module subclass with forward matching the reference. If overriding __init__, call super().__init__(). The evaluator calls model.npu(device=...) and model(*inputs); inherit these methods from nn.Module. Do not shadow npu, to, or __call__ with attributes such as self.npu = None. Pass torch.Tensor objects directly to Triton pointer parameters, not integer addresses from tensor.data_ptr(). Keep the operator computation in Triton. 
For a large elementwise tensor, launch a fixed grid of 256 programs and loop tiles with tl.num_programs(0). Do not wrap the grid size in min(); KernelGYM treats that as a decoy. A grid above 65535 programs can fail with an invalid coreDim.
A pure PyTorch body such as `return A * s`, or a ModelNew that defines __call__, is a decoy and scores 0. Import triton and triton.language as tl. Do not import triton.module. Generate ModelNew from the reference; do not copy a kernel from the user prompt or from another episode.
Try at most 3 candidates. After each write, run:
python3 /tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/kernelgym_final_client.py --url http://10.1.30.41:19001 --reference /tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/reference.py --kernel /tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/output/kernel_code.py --output /tmp/uni-agent-triton-episodes/level2_4_Matrix_vector_multiplication-9ef333458d2f416ebc1f9decb63f74c0/output/agent-eval/attempt-0.json --entry-point Model --backend triton --toolkit sandbox_v3 --correctness-trials 3 --performance-trials 10 --timeout 900 --poll-interval 2 --summary
On a retry, change attempt-0.json to attempt-1.json and so on. Read only the short JSON summary. Do not run verify.py or benchmark.py. The task runner scores the final file independently.
