# MG-WFBP Horovod fork — GPU functional port test (2026-07-21)

Repo: https://git.cse.iitk.ac.in/vrajb24/horovod_mgwfbp (`main`, b9bfd53). Functional test of
vanilla / MG-WFBP / static-schedule bypass on 2 GPUs, ResNet-50, np=2, bs 32/rank, 5 warmup + 20
measured batches. **All six success criteria passed. GPU ops path: NCCL (no fallback needed).**

## Environment
- 2x NVIDIA RTX PRO 2000 Blackwell (16 GB, sm_120), driver 590.48.01
- PyTorch 2.12.0.dev20260327+cu130 · CUDA toolkit 13.0 (pip wheels, /usr/local/cuda symlink)
- NCCL 2.29.7 · OpenMPI 4.1.2 · cmake 3.26.4 · python 3.11 (conda)
- Horovod 0.28.1 fork, editable install: nccl_built=22907, mpi_built=True, cuda_built=True, gloo=False
- Build flags: HOROVOD_GPU_OPERATIONS=NCCL HOROVOD_WITH_MPI=1 HOROVOD_WITH_PYTORCH=1
  HOROVOD_WITHOUT_TENSORFLOW=1 HOROVOD_WITHOUT_MXNET=1 HOROVOD_WITHOUT_GLOO=1
  HOROVOD_NCCL_LINK=SHARED HOROVOD_BUILD_CUDA_CC_LIST=120, pip install --no-build-isolation -e .

## Success criteria
1. **Build + import: PASS** — build exit 0 (horovod_build.log), `import horovod.torch` OK,
   `nm` shows MGWFBPConfig / MGWFBPStaticSchedule / GroupTracker symbols in mpi_lib_v2*.so.
2. **Vanilla on both GPUs: PASS** — exit 0; nvidia-smi during run: GPU0 100% / GPU1 99%,
   ~3.9 GB each (runs/vanilla_gpu.csv).
3. **MG-WFBP config load: PASS** — both ranks log `MG-WFBP: Parsed 322 tensor mappings into 8
   groups`, `Loaded configuration - model=resnet50 ... groups=8`, `Enabled with config from ...`
   (runs/mgwfbp_info.log; original run at warning level in runs/mgwfbp.log).
4. **Bypass ARMED + completes: PASS** — both ranks: `static schedule: ENABLED, warmup_target=10`
   then `ARMED (cross-rank sync) after 14 cycles ... 8 groups in schedule`; all batches complete
   after arming (runs/bypass.log).
5. **Loss agreement: PASS** — batch 1 bit-identical across modes (7.000089). First deviation at
   batch 2: max 8.2e-4. Grows chaotically later (max ~1.8 by batch 20) — SGD amplification of
   GPU reduction-order nondeterminism, expected; no algorithmic error signature.
6. **Batch times (informational)** — vanilla 166.3 ms · MG-WFBP 166.6 ms · bypass 166.6 ms
   (three-way tie, expected at 2-GPU scale; comm fully hidden under backward).

## Negotiate-allreduce timing (Horovod timeline, steady-state = 2nd half of run)
| metric | vanilla | MG-WFBP | bypass |
|---|---|---|---|
| NEGOTIATE_ALLREDUCE events | 2,576 | 2,542 | 0 |
| mean span / tensor | 13.40 ms | 3.82 ms | — (eliminated post-arm) |
| summed tensor-time | 34.5 s | 9.7 s | 0 |
| NCCL_ALLREDUCE mean (sub-op) | 3.30 ms | 1.28 ms | 1.29 ms |
| wall batch time (timeline on) | 167.1 ms | 166.8 ms | 166.7 ms |

Full run: vanilla and MG-WFBP negotiate all 4,025 tensor-instances (161 tensors x 25 iters);
bypass negotiates only the first 161 (iteration 1), arms, then replays the schedule with zero
negotiation. Spans are per-tensor and overlap each other and backward compute (they include
peer-wait), so totals are tensor-time, not wall time — compare relatively. The NCCL sub-op drop
(3.3 -> 1.3 ms) comes from the 8 fixed 16 MB groups producing more uniform fusion buffers than
vanilla's dynamic fusion. Traces: runs/*_tl.json (Chrome trace format, open in Perfetto/
chrome://tracing). Full parse: runs/timeline_analysis.txt, parser: scripts/parse_timeline.py.

## Deviations from the task sheet
- Warmup env var is `HOROVOD_MGWFBP_STATIC_WARMUP` (code-confirmed); `V6_BYPASS_WARMUP` from the
  task notes does not exist in the final tree. Fusion-threshold=0 was never set (known segfault).
- No pre-built config / driver shipped; config generated in-place with the repo's make_config.py
  greedy logic (161 tensors -> 8 groups <=16 MB, 102.2 MB). Driver taken from
  examples/param_sanganak/ and patched for CUDA (patches/source_changes.diff).
- torchvision unusable (nightly matching this torch purged from index; newer wheels fail with
  `operator torchvision::nms does not exist`) -> vendored ResNet-50 with torchvision-identical
  tensor names (patches/resnet50_local.py.new).

## Build fixes required (all environment/packaging; zero changes to fork C++)
1. CUDA toolkit from pip wheels: `lib64 -> lib` symlink; `pip install nvidia-cuda-cccl~=13.0`
   (nv/target headers); pin nvidia-cuda-crt + nvidia-nvvm to 13.0.88 (mixed 13.0/13.3 toolchain
   caused ptxas "Unsupported .version 9.3"); libcudart.so / libnccl.so dev symlinks.
2. setup.py: PEP 660 editable installs never hit the `sys.argv[1].startswith('develop')`
   unfound-framework filter -> made it unconditional (patches/source_changes.diff). This is
   why GUIDE.md says "don't pip install -e"; with the patch the pip route works.

## Bundle contents
- runs/            per-mode training logs, GPU utilization CSVs, timeline traces (*_tl.json),
                   timeline-run logs, timeline_analysis.txt
- horovod_build.log  final successful build log
- config/          mgwfbp_config_resnet50_np2.json
- patches/         source_changes.diff (train_simple.py + setup.py), resnet50_local.py.new
- scripts/         run_matrix.sh, run_timeline.sh, parse_timeline.py
