# Dev Notes Topic Map

Last updated: 2026-07-06

This map is the catalog for `/workspace/dev_notes`. If you are debugging MoE V2
for the first time, start with `START_HERE.md`, then use this map as the index.
The root directory should stay small: this map, the first-hour route, and topic
folders. Notes inside each folder may be current references, active design docs,
investigation logs, or archived QA context.

Status terms:

- `Active design`: live design/implementation work.
- `Current reference`: describes current behavior; not necessarily active work.
- `Current assessment`: current state plus known risks/TODOs.
- `Future design`: plausible direction, not the current implementation.
- `Decision record`: settled rationale; revisit only if assumptions change.
- `Resolved`: solved incident with useful architecture or future-design context.
- `Fix note`: bug/fix record.
- `Historical` / `Superseded`: old problem framing or design that has been
  replaced by newer notes.
- `Reference`: supporting background, repro notes, or saved fixture context.
- `Paused investigation`: deliberately stopped for now.
- `Archived`: preserved old QA/context.
- `Snapshot`: time-sensitive external status; recheck before relying on it.

## First Hour

| Topic | Status | Read when |
| --- | --- | --- |
| [MoE V2 debugging route](START_HERE.md) | Current reference | Starting a debugging session and needing the shortest route through architecture, mode identification, forward paths, DDP, optimizer, checkpointing, EP/NVSHMEM, FP8, and PP notes. |

## Maintenance

Folder: `maintenance/`

| Topic | Status | Read when |
| --- | --- | --- |
| [Merge main into MoE branch plan](maintenance/main_merge_plan_2026_05.md) | Active design | Planning the `origin/main` into `tianhua/olmoe-dev-v2` integration, expected conflicts, breakage risks, and verification order before doing the actual merge. |
| [OLMoE3 midtrain data prewarm](maintenance/olmoe3_midtrain_data_prewarm.md) | Current reference | Warming the OLMoE3 midtraining data cache before a debug run, interpreting long `Gathering instance indices` stalls, and comparing the midtraining source mixture with the static pretraining mix. |
| [LC FA4 intra-doc attention workload imbalance](maintenance/lc_fa4_intra_doc_attention_workload_imbalance.md) | Current assessment / benchmark result | Investigating long-context rank power imbalance from packed document-length variation under FA4 intra-document masking, including the 64k benchmark result and rerun commands. |

## MoE V2

Folder: `moe/`

| Topic | Status | Read when |
| --- | --- | --- |
| [MoE V2 architecture overview](moe/v2_architecture_overview.md) | Current reference | Starting from scratch or trying to see how the MoE model, train module, EP/DDP, optimizer, FP8, checkpointing, and PP notes fit together. |
| [MoE V2 train module orchestration](moe/train_module_orchestration.md) | Current reference | Understanding what `MoEV2TransformerTrainModule` owns: mesh construction, setup order, PP schedule attachment, prewarm, train/eval loops, optimizer calls, and checkpoint hooks. |
| [MoE global load balancing loss](moe/global_load_balancing_loss.md) | Active design | Designing Megatron-style online global router load-balancing loss for the new DDP MoE stack, including math, process groups, runtime overhead, reset lifecycle, and tests. |
| [DDP model topology and residual slots](moe/ddp_model_topology_and_slots_design.md) | Active design | Designing how OLMoE/Qwen fused transformer MoE models and Nemotron-like Mamba/attention/MoE hybrid models can share the MultiGroupDDP MoE stack without changing the global PP/checkpoint block unit. |
| [GDN vs FusedAttentionV2 performance problem](moe/gdn_vs_fused_attention_performance.md) | Current assessment / benchmark result | Investigating why the s004-like GDN hybrid MoE is much slower than the full-attention counterpart on Blackwell, with standalone mixer timing, nsys profiles, and interpretation of FLA vs FA4 kernels. |
| [MoE V2 context parallelism](moe/context_parallel.md) | Current reference | Understanding CP mesh folding, DP x CP dense sync, shared EP workers, PP input sharding, support status, tests, and the testrun CP wrapper. |
| [MoE V2 supported-mode snapshot](moe/supported_modes.md) | Snapshot | Quickly identifying whether a BF16/FP8, `sync_1d`/`no_sync_1d`/`rowwise_nvshmem`/`rowwise_wave`, TBO/no-TBO, PP/no-PP, OLMo/Torch symmetric-memory combination is current, experimental, legacy, controlled, or fails closed. |

## Checkpointing

Folder: `checkpointing/`

| Topic | Status | Read when |
| --- | --- | --- |
| [MoE FP8 checkpoint save memory and topology portability](checkpointing/moe_fp8_save_memory_and_topology_portability.md) | Resolved / future design | Investigating the fixed FP8 save OOM, checkpoint memory logging, or the longer-term topology-portable checkpoint format. |

## FP8

Folder: `fp8/`

| Topic | Status | Read when |
| --- | --- | --- |
| [FP8-only MoE expert params plan](fp8/moe_expert_params_fp8_only_plan.md) | Active design | Reducing resident expert-weight copies and moving expert model storage toward FP8 caches. |
| [MXFP8 linear attention projections](fp8/mxfp8_linear_attention_projections.md) | Current reference / active tuning | Understanding `MXFP8Linear`, optimizer-owned FP8 weight stores, fused attention projection caches, and full MXFP8 backward math. |
| [MXFP8 scale rounding modes](fp8/mxfp8_scale_rounding.md) | Current reference / active design | Defaulting to TE/Megatron-style `rceil`, preserving env-controlled `floor`, and gating optional TE Q/DQ backends. |
| [Rowwise EP FP8 no-TBO assessment](fp8/rowwise_ep/ep_no_tbo_assessment.md) | Current assessment | Deciding whether the current rowwise FP8 EP path is ready for controlled runs. |
| [Rowwise EP FP8 fused autograd](fp8/rowwise_ep/fused_autograd.md) | Current reference / tuning TODOs | Understanding the fused rowwise FP8 dispatch-experts-combine autograd node and remaining backward hot spots. |
| [Rowwise FP8 paired q/scales communication](fp8/rowwise_ep/paired_q_scales_comm.md) | Active design / benchmark note | Designing and benchmarking paired or packed q/scales rowwise NVSHMEM dispatch/combine operations to reduce route traversal and per-route RMA overhead. |
| [Rowwise FP8 unwritten capacity rows](fp8/rowwise_ep/unwritten_capacity_rows.md) | Fix note / decision record | Understanding why unwritten rowwise FP8 capacity rows are allowed only when expert offsets exclude them, and why hot-path zeroing is diagnostic-only. |
| [MXFP8 Wgrad kernel problem](fp8/kernels/wgrad_kernel_problem.md) | Historical design note | Reviewing why exact natural-layout MXFP8 Wgrad is not the current path. |
| [Two-chunk MXFP8 quantization](fp8/kernels/two_chunk_mxfp8_quantization.md) | Decision record / tuning TODOs | Understanding why rowwise FP8 recompute-mode up/gate save-Q uses two half-width quantization kernels instead of one full-width kernel. |
| [PyTorch FP8 autograd status QA](fp8/pytorch_fp8_autograd_status_qa.md) | Snapshot | Reasoning about PyTorch FP8 dtype/autograd limitations. Recheck upstream release status before citing as current. |
| [Fused SwiGLU and MXFP8 quantization QA](fp8/archive/fused_swiglu_quant_qa.md) | Archived QA | Looking for historical kernel-tuning ideas around fused SwiGLU + rowwise MXFP8 quantization. |

## DDP

Folder: `ddp/`

| Topic | Status | Read when |
| --- | --- | --- |
| [OLMo DDP promotion thread](ddp/olmo_ddp_promotion_thread.md) | Active implementation thread | Tracking progress, decisions, branch commits, and next steps while promoting the MoE V2 DDP stack to `OLMoDDPModel` and `OLMoDDPTrainModule`. |
| [MoE multi-group DDP backend](ddp/multigroup_ddp_backend.md) | Current reference | Understanding why MoE V2 uses OLMo-owned DDP instead of FSDP, stock DDP, or `replicate()`, and how grad buffers, FP8, PP, EP groups, and the optimizer fit together. |
| [Torch compile embedding backward nondeterminism](ddp/torch_compile_embedding_backward_nondeterminism.md) | Fix note / investigation record | Debugging run-to-run divergence where the first pre-optimizer diff is `module.embeddings.weight`, especially with `torch.compile(self.forward_embed)`, repeated token IDs, and deterministic-kernel tradeoffs. |

## Optimizer

Folder: `optimizer/`

| Topic | Status | Read when |
| --- | --- | --- |
| [MoE Fused V2 optimizer state layout](optimizer/moe_fused_v2_optimizer_state_layout.md) | Current reference / future layout note | Understanding MoE optimizer parameter groups, DTensor state sharding, state suffixes, gradient intake, EP checkpoint layout, or the future concat-then-shard idea. |

## Expert Parallel Runtime

Folder: `expert_parallel/`

| Topic | Status | Read when |
| --- | --- | --- |
| [MoE block forward path map](expert_parallel/forward_paths/moe_block_forward_paths.md) | Current reference | Understanding which MoE forward implementation runs for no-EP, sync 1D EP, no-sync EP, rowwise EP, TBO, and rowwise FP8 combinations. |
| [NCCL vs NVSHMEM for expert parallel](expert_parallel/backends/nccl_vs_nvshmem.md) | Decision record | Choosing or revisiting the EP communication backend. |
| [OLMo rowwise EP vs DeepEP](expert_parallel/backends/olmo_rowwise_ep_vs_deepep.md) | Comparison note | Comparing OLMo's rowwise no-sync EP runtime with DeepEP V2/V1 as a possible future communication backend. |
| [DeepEP, DeepGEMM Mega MoE, and OLMo rowwise EP](expert_parallel/backends/deepep_deepgemm_mega_moe_vs_olmo_rowwise.md) | Current assessment / future design | Understanding DeepEP V1/V2, DeepGEMM Mega MoE wave scheduling, rank-dedup traffic, and why the OLMo-owned BF16 MegaMoE path stayed experimental. |
| [DeepEP wave overlap stretch and fine-grained control](expert_parallel/backends/deepep_wave_overlap_stretch_and_fine_grained_control.md) | Current investigation / design note | Investigating why DeepEP source-token-major waves stretch CUTLASS grouped GEMMs, what CUTLASS and DeepEP source imply about stream-level overlap, and which fine-grained scheduling controls are worth testing next. |
| [GEMM value distribution timing pitfall](expert_parallel/backends/gemm_value_distribution_timing.md) | Reference / benchmark pitfall | Debugging backend comparisons where grouped GEMM or dense GEMM timing changes because expert weights are empty, zero, constant, random-sign, or continuous random values. |
| [DeepEP V2 same-routing GEMM slowdown investigation](expert_parallel/backends/archive/deepep_v2_same_routing_expert_gemm_slowdown_report.md) | Archived | Reviewing the original, now-contaminated DeepEP GEMM slowdown suspicion; replaced by the GEMM value distribution timing pitfall note. |
| [OLMo HybridEP-style wave EP design](expert_parallel/backends/olmo_hybridep_wave_ep_design.md) | Historical design checkpoint | Historical record for the removed OLMo-owned BF16 MegaMoE megakernel experiment. Current wave work lives in `rowwise_wave` and the standalone DeepEP V2 wave benchmark path. |
| [OLMo-owned vs Torch symmetric memory](expert_parallel/nvshmem/olmo_vs_torch_symmetric_memory.md) | Current reference | Understanding `OLMO_USE_OWN_SYMM_MEM`, OLMo-owned NVSHMEM allocation, Torch `_symmetric_memory`, and which backend supports each EP no-sync path. |
| [Rowwise dispatch/combine GET/PUT kernel stack](expert_parallel/nvshmem/rowwise_dispatch_combine_get_put.md) | Current reference | Building the right mental model across logical dispatch/combine, Python autograd names, C++/CUDA wrappers, and NVSHMEM GET/PUT primitives. |
| [Rowwise NVSHMEM collective launch preflight](expert_parallel/nvshmem/rowwise_collective_launch_preflight.md) | Fix note | Debugging `NVSHMEMX_ERROR_INVALID_VALUE` / "One or more PEs cannot launch" after the NVSHMEM 3.7 upgrade, or deciding safe `rowwise_nblocks` values. |
| [Rowwise NVSHMEM compile + recompute metadata mismatch](expert_parallel/nvshmem/rowwise_compile_recompute_metadata_mismatch.md) | Fix note / validation record | Debugging `torch.compile` + non-reentrant recompute failures in rowwise NVSHMEM, especially checkpoint metadata mismatch, route-map `argsort`, or detached metric side effects. |
| [Symmetric buffer lifetime leases](expert_parallel/nvshmem/symmetric_buffer_lifetime_leases.md) | Current reference / fix note | Understanding how EP no-sync rowwise symmetric buffers avoid PP lifetime bugs, stale dispatch payloads, dynamic symmetric-memory allocation, setup-dependent lease vs scratch behavior under recompute, or the FP8 combine-gather cache-miss lease leak. |
| [TBO comm stream ordering](expert_parallel/nvshmem/tbo_comm_stream_ordering.md) | Fix note | Debugging rowwise EP two-batch-overlap ordering or NVSHMEM stream selection. |
| [NVSHMEM bootstrap world and teams](expert_parallel/nvshmem/bootstrap_world_and_teams.md) | Reference | Debugging NVSHMEM initialization, teams, process-group assumptions, or allocation-sequence padding. |
| [IBGDA PUT source memory requirement](expert_parallel/nvshmem/ibgda_put_source_memory_requirement.md) | Reference / repro | Debugging cross-node NVSHMEM IBGDA hangs or source-memory visibility. |
| [CUDA Graphs for a training runtime](expert_parallel/cudagraph/cuda_graphs_training_design_note.md) | Active design / current reference | Designing the next CUDA Graph direction after the failed static rowwise path: graph-aware runtime ownership, static buffers, graph pools, microbatch slots, forward/backward capture, and PP schedule liveness. |
| [Static CUDA graph progress](expert_parallel/cudagraph/static_cudagraph_progress.md) | Historical / paused investigation | Reviewing the older failed static-shape EP no-sync rowwise CUDA graph path, especially why PP activation lifetimes made the narrow static-slot approach too risky and copy-heavy. |

## Pipeline Parallel

Folder: `pipeline_parallel/`

| Topic | Status | Read when |
| --- | --- | --- |
| [PP dry-run acceleration plan](pipeline_parallel/pp_dry_run_acceleration_plan.md) | Active design / implementation note | Understanding independent-stage PP dry-run warmup, why buffer high-water still comes from the full training schedule, and when to use full true-PP validation. |

### 1F1B-V

Folder: `pipeline_parallel/1f1b_v/`

| Topic | Status | Read when |
| --- | --- | --- |
| [Implementation notes](pipeline_parallel/1f1b_v/implementation_notes.md) | Current assessment / tuning TODOs | Understanding the implemented 1F1B-V runtime, memory/throughput measurements, overlap policy, and remaining speed experiments. |
| [General schedule problem](pipeline_parallel/1f1b_v/general_schedule_problem.md) | Historical problem statement | Reading the original 1F1B-V scheduling problem framing; superseded by the implemented generic symbolic generator notes. |
| [Schedule optimizer design](pipeline_parallel/1f1b_v/schedule_optimizer_design.md) | Superseded design note | Reviewing the older exact-oracle/pattern-generator plan; production now uses the generic symbolic generator and later tuning notes. |
| [PP5 M8 reference fixture backup](pipeline_parallel/1f1b_v/fixtures/pp5_m8_reference_fixture_backup.txt) | Fixture | Comparing generated schedules against the saved reference case. |
| [Pattern generator advice](pipeline_parallel/1f1b_v/archive/advice_on_pattern_generator.md) | Archived QA | Historical rationale for using a symbolic pattern generator instead of a greedy ready queue. |

### Interleaved 1F1B

Folder: `pipeline_parallel/interleaved_1f1b/`

| Topic | Status | Read when |
| --- | --- | --- |
| [Runtime notes](pipeline_parallel/interleaved_1f1b/runtime_notes.md) | Current reference | Understanding OLMo's custom loop-style interleaved 1F1B schedule, PP stage placement, P2P overlap, and DDP sync timing. |

### Pipeline P2P

Folder: `pipeline_parallel/p2p/`

| Topic | Status | Read when |
| --- | --- | --- |
| [One-sided pipeline P2P design](pipeline_parallel/p2p/one_sided_pipeline_p2p_design.md) | Future design | Investigating pipeline P2P overlap, NCCL send/recv residency, or one-sided alternatives. |
| [NCCL versioning for RMA extension](pipeline_parallel/p2p/nccl_versioning_for_rma_extension.md) | Reference | Sorting out compiled NCCL, packaged NCCL, runtime `libnccl.so`, and RMA API availability. |

### Pipeline Bugs

Folder: `pipeline_parallel/bugs/`

| Topic | Status | Read when |
| --- | --- | --- |
| [PP rowwise dispatch buffer lifetime bug](pipeline_parallel/bugs/pp_rowwise_dispatch_buffer_lifetime_bug.md) | Fix note | Reviewing the PP + EP rowwise no-sync Wgrad corruption that motivated symmetric-buffer lifetime leases. |

## Maintenance Rules

- Put new notes in a topic folder, not directly under `dev_notes/`.
- Add every new note to this map with a one-line "read when" description.
- Mark notes with the status terms above so readers know whether the note is
  live work, current reference material, or historical context.
- Prefer specific filenames over generic names like `README.md`.
- If a note becomes stale but still useful, move it into a topic-local `archive/` folder and say what replaced it.
