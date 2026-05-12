# 1F1B-V Pattern Generator Advice

Status: archived QA note. The active design notes are
`../implementation_notes.md`, `../general_schedule_problem.md`, and
`../schedule_optimizer_design.md`.

Yes. My advice is: stop trying to make a ready-queue greedy scheduler behave like 1F1B-V. Dependency correctness is not enough. 1F1B-V is a patterned schedule, and the bubbles are part of the pattern. A greedy scheduler will keep finding “legal” work that the paper/playground schedule intentionally delays, which is exactly the failure mode described in your note: ready backwards get pulled too early, causing long bursts and a different activation profile.  ￼

The key implementation decision

For OLMo, implement 1F1B-V as:

symbolic 1F1B-V pattern generator
        ↓
symbol-to-PipelineAction adapter
        ↓
existing validator / runtime

Do not generate PipelineActions directly with local readiness priorities.

The Sea AI Lab code is already close to what you need. It constructs a repeated six-symbol pattern using:

F f B b W w

and then transforms it into scheduled nodes. In their Megatron graph adapter, B is costed as b + w, and W/w are dropped before returning final graph nodes; that is appropriate for their graph representation, but not for your slotted OLMo representation.  ￼

For OLMo, the right adaptation is:

F  -> low-stage FORWARD
f  -> high-stage FORWARD
B  -> high-stage FULL_BACKWARD
W  -> high-stage FULL_BACKWARD_CONT
b  -> low-stage FULL_BACKWARD
w  -> low-stage FULL_BACKWARD_CONT

So: do not drop W/w. In your system, W/w are exactly the continuation slots B_.

That is probably the most important point.

Why your current greedy generator is the wrong shape

Your current fallback does roughly this:

for each global time step:
    find ready forwards
    find ready backwards
    pick one based on local priority / activation count / last op

That will always be fragile, because the desired schedule is underdetermined by dependencies. Many legal schedules exist. The 1F1B-V paper/playground shape is one particular legal schedule with a carefully chosen periodic phase.

For example, in the PP=5/m=8 reference, rank 4 should warm up like:

4F1 5F1 4F2 5F2 4F3 5F3 4F4 5F4

then enter short packets like:

5B1 5B_1 4B1 4B_1
4F5 5F5 5B2 5B_2 4B2 4B_2
4F6 5F6 5B3 5B_3 4B3 4B_3
...

A greedy scheduler sees legal work and tends to make this into longer forward or backward bursts. That is not a small priority bug; it is the wrong abstraction.  ￼

Concrete implementation plan

I would replace _generate_1f1b_v_pipeline_order() with a two-stage path:

def _generate_1f1b_v_pipeline_order(self) -> dict[int, list[Optional[PipelineAction]]]:
    p = self.pp_group_size
    m = self._n_microbatches
    symbols = generate_1f1bv_symbol_table(p, m)
    pipeline_order = convert_1f1bv_symbols_to_actions(symbols, p)
    pipeline_order = trim_all_rank_trailing_bubbles(pipeline_order)
    pipeline_order = pad_to_max_length(pipeline_order)
    return pipeline_order

Stage 1: generate the symbolic table

Port the upstream pattern construction almost literally:

create_whole_pattern(p)
init_repeated_schedule(p, m, patterns)
clear_invalid_index(...)
process_warmup_without_increasing_peak_mem(...)

The output should be a table like:

rank 0: F F F ... f B W ...
rank 1: . F F ... f B W ...
rank 2: . . F ...
...

where each cell is one of:

"F", "f", "B", "W", "b", "w", " "

For PP=5, the stable packets should look like variants of these six-symbol cycles:

rank 4: F f B W b w
rank 3: F b w f B W
rank 2: f F b w B W
rank 1: f B W b w F
rank 0: f B W F b w

The phase may be shifted depending on where you start printing, but the important thing is that the symbolic table has a six-slot periodic structure and short packets, not greedy bursts.

Stage 2: convert symbols to OLMo actions

The adapter should be simple and strict.

def convert_1f1bv_symbols_to_actions(
    symbols: list[list[str]],
    p: int,
) -> dict[int, list[Optional[PipelineAction]]]:
    rows: dict[int, list[Optional[PipelineAction]]] = {}
    num_stages = 2 * p
    for rank, row in enumerate(symbols):
        low_stage = rank
        high_stage = num_stages - 1 - rank
        next_mb = {
            "F": 0,
            "f": 0,
            "B": 0,
            "b": 0,
        }
        pending_cont: Optional[tuple[str, int, int]] = None
        actions: list[Optional[PipelineAction]] = []
        for t, sym in enumerate(row):
            if sym == " ":
                if pending_cont is not None:
                    raise AssertionError(
                        f"rank={rank}, time={t}: bubble between backward and continuation"
                    )
                actions.append(None)
                continue
            if sym == "F":
                mb = next_mb["F"]
                next_mb["F"] += 1
                actions.append(PipelineAction(low_stage, FORWARD, mb))
            elif sym == "f":
                mb = next_mb["f"]
                next_mb["f"] += 1
                actions.append(PipelineAction(high_stage, FORWARD, mb))
            elif sym == "B":
                mb = next_mb["B"]
                next_mb["B"] += 1
                pending_cont = ("W", high_stage, mb)
                actions.append(PipelineAction(high_stage, FULL_BACKWARD, mb))
            elif sym == "W":
                if pending_cont != ("W", high_stage, next_mb["B"] - 1):
                    raise AssertionError(
                        f"rank={rank}, time={t}: W is not the immediate continuation of B"
                    )
                _, stage, mb = pending_cont
                actions.append(PipelineAction(stage, FULL_BACKWARD_CONT, mb))
                pending_cont = None
            elif sym == "b":
                mb = next_mb["b"]
                next_mb["b"] += 1
                pending_cont = ("w", low_stage, mb)
                actions.append(PipelineAction(low_stage, FULL_BACKWARD, mb))
            elif sym == "w":
                if pending_cont != ("w", low_stage, next_mb["b"] - 1):
                    raise AssertionError(
                        f"rank={rank}, time={t}: w is not the immediate continuation of b"
                    )
                _, stage, mb = pending_cont
                actions.append(PipelineAction(stage, FULL_BACKWARD_CONT, mb))
                pending_cont = None
            else:
                raise AssertionError(f"Unexpected 1F1B-V symbol: {sym!r}")
        if pending_cont is not None:
            raise AssertionError(f"rank={rank}: row ended during backward continuation")
        rows[rank] = actions
    return rows

The important details are:

B and W share the same microbatch.
b and w share the same microbatch.
W/w are not independent operations.
W/w must immediately follow their B/b.
Activation should be released at W/w, not at B/b.

What to remove or quarantine

I would not keep the current greedy path as the production fallback for 1F1B-V.

This part should become a debug-only experiment:

ready_bwd = ...
ready_fwd = ...
held_activations = ...
target_held_activations = ...
last_compute_kind = ...
consecutive_compute_count = ...

Those heuristics can produce dependency-correct schedules, but they will keep failing the “paper/playground shape” requirement for some p, m.

A safer structure is:

custom_1F1B_V:
    only pattern-based generator
custom_1F1B_V_greedy_debug:
    current ready-queue generator, if you still want it for experiments

Important runtime note

Your validator says backward dependencies should be satisfied only after FULL_BACKWARD_CONT. That is right for schedule generation.

But in the runtime, be careful not to blindly move P2P posting from FULL_BACKWARD to FULL_BACKWARD_CONT unless you also change the matching send side. A reasonable model is:

FULL_BACKWARD:
    run full backward compute
    post/send gradient
FULL_BACKWARD_CONT:
    reserved continuation slot
    logical completion point for dependency/activation release

So for the table generator:

backward dependency time = B_ completion

For communication posting:

keep send/recv pairing consistent with the executor

The schedule table and the communication implementation do not have to use the same symbolic “completion” moment, as long as the runtime never consumes the gradient before the continuation slot’s logical dependency is satisfied.

Tests I would add immediately

Use your PP=5/m=8 reference as the golden test. The generator should exactly match it after converting from symbols to PipelineAction.  ￼

Then add invariant tests for many sizes:

p ∈ {2, 3, 4, 5, 6, 8, 16}
m ∈ {1, 2, p - 1, p, p + 1, 2p, 4p}

For each case, assert:

every F(stage, mb) appears exactly once
every B(stage, mb) appears exactly once
every B_(stage, mb) appears exactly once
B_ immediately follows B
forward dependencies hold
backward dependencies hold after B_
stage ownership follows rank = min(stage, 2p - 1 - stage)
no rank has unresolved pending continuation

I would also add shape tests, not only dependency tests:

no long steady-state F-only or B-only bursts
rank p-1 enters short packets like F f B W b w
activation residency is bounded and roughly balanced
schedule length grows roughly linearly by six local slots per additional microbatch

For PP=5/m=8 specifically, keep the expected activation peaks:

rank 0: 7
rank 1: 8
rank 2: 8
rank 3: 8
rank 4: 8

The debugging order I recommend

1. First make the symbolic table match PP=5/m=8. Do not involve distributed runtime.
2. Then convert symbols to PipelineActions.
3. Then run your existing validator.
4. Then compare the generated table to the oracle.
5. Only after that, run training.

The most likely bug is not in stage ownership or communication anymore. It is that the generator is choosing legal actions instead of following the six-symbol 1F1B-V pattern.

So the shortest practical answer is:

Port the upstream pattern generator, keep W/w, map W/w to FULL_BACKWARD_CONT, and delete the greedy ready-queue generator for production 1F1B-V.

Implementation status:

This has now been implemented in `CustomSchedule1F1BV`:

- the general schedule path generates a symbolic `F/f/B/W/b/w` table;
- `W/w` are preserved and converted to `FULL_BACKWARD_CONT`;
- the old ready-queue scheduler is no longer the production path and is kept only as a debug method;
- the PP=5, m=8 reference is represented as a symbolic fixture that flows through the same symbol-to-action adapter;
- the PP=5, m=8 generated table still exactly matches the extracted reference plot;
- generation has been sanity-checked for the large supported case `p=16, m=256`.
