vLLM Package Structure

The vllm/ Python package is organized into several subpackages corresponding to the core components of the vLLM inference engine. These include modules for the engine, scheduling, model execution, distributed support, configuration, and I/O among others. Together they implement vLLM’s high-throughput, memory-efficient inference loop. Key subdirectories and their roles are:

vllm/engine/ – LLM Engine and Scheduler: this contains the main LLMEngine and AsyncLLMEngine classes, which orchestrate the request loop. LLMEngine “receives requests from clients and generates texts from the LLM” by managing a tokenizer, model (possibly sharded), and GPU memory for KV caches
nm-vllm.readthedocs.io
. It implements the iterate-step loop: adding new requests, invoking the scheduler to pick what to run, executing model steps, and post-processing outputs. For example, in LLMEngine.step(), the engine calls scheduler.schedule() to decide which sequence-groups to run and which KV blocks to swap, then passes this to the model executor via execute_model(...)
medium.com
. The async variant (AsyncLLMEngine) wraps this for non-blocking serving.

Important classes/functions in vllm/engine/ include:

LLMEngine – the core engine class (docstring: “main class for the vLLM engine…utilizes iteration-level scheduling and efficient memory management to maximize throughput”
nm-vllm.readthedocs.io
). Key methods include add_request() (to queue a new inference request), step()/step_async() (advance one scheduling step), and internal helpers to manage sequences and tokenization.

AsyncLLMEngine – an async wrapper for non-blocking serving (used by the vllm.AsyncLLM API).

engine/arg_utils.py – defines EngineArgs, the command-line/API arguments for engine configuration.

engine/metrics.py – StatLogger and Stats for recording throughput/latency metrics.

engine/output_processor/ – output-processing utilities. Contains classes like SequenceGroupOutputProcessor and StopChecker for handling beam search, stopping criteria, and formatting outputs.

The engine also initializes a Scheduler (see below) and a model executor (see model_executor). During initialization it picks the appropriate executor class (e.g. GPUExecutor, RayGPUExecutor, CPUExecutor, etc.) based on the device and parallel config
nm-vllm.readthedocs.io
. For example, in LLMEngine.from_engine_args(), the code selects:
vllm/core/ (often implicitly used) – Scheduler & Memory Manager: Contains the request scheduler and block/KV cache management. The key class is Scheduler (in vllm/core/scheduler.py), which maintains the queue of active SequenceGroups and decides at each “step” whether to prefill new requests or decode existing ones. It enforces a first-come-first-serve (FCFS) policy: always finish older requests first, possibly swapping (or recomputing) the KV cache of a low-priority “victim” request if GPU memory is full. The scheduler returns a SchedulerOutputs object indicating which sequence-groups to advance and which KV blocks to swap in/out. For example, at each step the engine does:

The scheduler relies on a BlockSpaceManager (or BlockSpaceManagerV2) to allocate fixed-size blocks of KV cache for each sequence and manage swap to CPU memory. The config option use_v2_block_manager enables the newer block manager implementation
hiascend.com
. Notably, vLLM avoids costly GPU↔CPU transfers by dropping the victim’s KV cache and remembering only the generated tokens, then recomputing the cache later
medium.com
. (In practice, when a running request is forced out of GPU memory, its future tokens are appended to the prompt and it is treated as a new request, so its cache can be rebuilt cheaply
medium.com
.) This strategy and others (e.g. prefix-caching, multi-step scheduling) maximize throughput with limited memory.

In summary, vllm/core/ implements the core scheduling and memory logic: classes like Scheduler, ScheduledSequenceGroup, and associated data structures. (Exact class names may vary, but see imports in 
nm-vllm.readthedocs.io
 which import Scheduler and SchedulerOutputs from vllm.core.scheduler.)

vllm/model_executor/ – Model Runners and Multi-Step Decoding: This subpackage contains the code that actually runs the LLM forward passes, handling different model architectures and potentially multi-step or parallel execution. Key components likely include: an abstract ExecutorBase (now under vllm.executor in older versions) and concrete model-execution classes (GPUExecutor, CPUExecutor, etc.), plus hooks for multi-step decoding. Although much of this code was under vllm.executor in earlier versions, current structure is indicated by docs (e.g. “vllm/model_executor/models” directory). For example, in [108†L472-L481] we saw executor classes (RayGPUExecutor, MultiprocessingGPUExecutor, CPUExecutor, GPUExecutor) being selected – these inherit from a common base to manage model execution and device communication.

Additionally, model_executor/models/ likely contains model-specific code (Hugging Face model wrappers, weight loaders, etc.) and registries. The vllm/model_executor/models/registry.py tracks loaded model classes, and interfaces (e.g. a base HasInnerState protocol) enforce how to run the model per step. The Executor classes use these to perform generation. In summary, model_executor integrates with the parallel execution engine (e.g. Ray or multiprocessing) to slice the model graph and run each token-generation step on the GPUs.

vllm/distributed/ – Distributed Parallel Support: Contains utilities for multi-node multi-GPU inference. vLLM supports tensor-parallel and pipeline-parallel inference (Megatron-LM style) across GPUs/nodes
docs.vllm.ai
. The ParallelConfig (in vllm.config) specifies pipeline_parallel_size and tensor_parallel_size, and a distributed_executor_backend ("ray" or "mp")
hiascend.com
hiascend.com
. By default, multi-node runs use Ray and single-node runs use Python multiprocessing
docs.vllm.ai
. The code in vllm.distributed manages device-to-device communication (e.g. via NCCL or Ray actors) and state (often hidden in ParallelState and communicator classes). For example, Ray GPU executors use Ray to launch workers; CPU executors use shared memory. In practice, the engine invokes initialize_ray_cluster() if using Ray (see [108†L476-L479]), then uses RayGPUExecutor or MultiprocessingGPUExecutor. vLLM’s docs note:

“vLLM supports distributed tensor-parallel and pipeline-parallel inference and serving. The implementation includes Megatron-LM’s tensor parallel algorithm.”
docs.vllm.ai
.

In summary, vllm/distributed/ ensures that requests can be served over many GPUs/nodes, by partitioning the model and KV caches across workers.

vllm/config/ – Configuration Dataclasses: Contains classes (annotated dataclasses) for all engine settings. Important configs include ModelConfig, CacheConfig, DecodingConfig, ParallelConfig, SchedulerConfig, DeviceConfig, LoRAConfig, etc. These define model names, quantization options, memory limits, parallelism, scheduling parameters, etc. For example, ParallelConfig includes fields like pipeline_parallel_size and tensor_parallel_size, plus distributed_executor_backend
hiascend.com
hiascend.com
. SchedulerConfig includes settings like max_num_batched_tokens, max_num_seqs, max_model_len, use_v2_block_manager, preemption_mode, etc.
hiascend.com
hiascend.com
. The EngineArgs class (in engine/arg_utils.py) is used to populate these configs from command-line or API inputs. These config modules allow vLLM to be highly customizable without changing code.

vllm/inputs/ – Input Handling: Defines how raw input prompts or embeddings are represented. The LLMInputs class encapsulates tokenized inputs, attention masks, and (for multi-turn dialog) conversation history. PromptInputs may cover specialized prompts. These classes convert the user’s text or embedding into the tensors that will be fed into the model.

vllm/outputs/ – Output Handling: Defines output data structures. Key classes include RequestOutput (the generated text or logits for a single request) and EmbeddingRequestOutput (for models run in embedding/pooling mode). There are factories and output containers (SequenceGroupOutput, etc.) to collect tokens generated each step and to apply the stopping criteria. The engine’s output processor (in engine/output_processor/) uses these to assemble final outputs per request.

vllm/sequence/ – Sequence Management: Contains classes like Sequence, SequenceGroup, SequenceGroupMetadata, and status enums. A Sequence holds one generation stream (possibly one of a beam), including token IDs and block-ids. A SequenceGroup groups all sequences for a single request. SequenceGroupMetadata and ScheduledSequenceGroup hold scheduling info. These are used by the scheduler and engine to track progress of each request and its token blocks through the pipeline.

vllm/engine/output_processor/ – Post-Processing: (Within engine/ subpackage) Modules like stop_checker.py and util.py implement logic for stopping (e.g. on EOS token or max length) and for assembling final outputs from per-step outputs. For instance, StopChecker enforces length limits and aborts sequences as needed.

vllm/engine/metrics.py – Statistics: Implements StatLogger that periodically logs engine statistics (throughput, latencies, cache usage). These are used when log_stats is enabled.

vllm/logger.py – Logging Setup: Utilities for initializing the Python logger.

vllm/lora/ – LoRA Support: Contains classes for LoRA (Low-Rank Adaptation) inference, e.g. LoRARequest. The engine can load and apply LoRA adapters to the base model.

vllm/pooling_params.py and vllm/sampling_params.py – Inference Parameters: Define the types of request parameters. SamplingParams holds generation parameters (e.g. top-k, temperature, max new tokens) for sampling decoding. PoolingParams holds parameters for embedding/pooling mode.

vllm/transformers_utils/ – Tokenizer Utilities: Abstractions around Hugging Face tokenizers. Contains Detokenizer (to convert token IDs back to strings) and tokenizer_group.py (to manage pools of tokenizers, e.g. for batch tokenization or LoRA multi-tokenizer).

vllm/usage/ – Usage Statistics: Tools for collecting and reporting usage stats (counts of tokens, model name, etc.) for telemetry (opt-in).

vllm/utils/ – Helper Utilities: Miscellaneous helpers. For example, Counter (used in the engine to generate unique sequence IDs).

In sum, the vllm/ package breaks the vLLM system into modular pieces. The Engine submodule glues everything together (using classes from the other modules), running an inference loop that repeatedly schedules requests, runs model execution (via the model_executor), manages memory/cache (via core), and handles inputs/outputs. Configuration classes tie it together, and distributed code enables scaling out across GPUs/nodes. Throughout, we see emphasis on scheduling policies (max tokens per step, FCFS queuing), memory management (KV cache blocks, swap/drop strategies), and extensible model support (pluggable models and executors).

Core references: the LLMEngine docstring and code describe the engine’s role
nm-vllm.readthedocs.io
; the scheduler and executor interplay is shown in the engine step code
medium.com
. Scheduler and parallel config options in the code (e.g. SchedulerConfig, ParallelConfig) enumerate key parameters
hiascend.com
hiascend.com
. Finally, the vLLM documentation notes the distributed capabilities: “vLLM supports distributed tensor-parallel and pipeline-parallel inference… (Megatron-LM)… with Ray (multi-node) or multiprocessing (single-node)”
docs.vllm.ai
docs.vllm.ai
. These collectively explain how the vllm/ modules work together to deliver high-throughput LLM serving.
