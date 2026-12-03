# Recipe RC CPU failures

The baseline is `e6ad1ff82fe17658de6547ce3e36e79be3e10c59` from upstream pin `d474b74d5a892b2cd1cc8fc50cb17946e2a539bb` and 28 recipe patches in Dockerfile order. The 50 reported failures were reproduced. One violates the engine setting contract, and 49 are stale tests after recipe changes. None of these 50 depends on the host lacking a GPU.

## Reproduction

I ran the same 50 parametrized cases at every prefix from 0 through 28, using CPU PyTorch 2.13.0 and `CUDA_VISIBLE_DEVICES=`. The unmodified recipe also has two earlier CPU-only blockers. Patch 0005 imports a module that needs FlashInfer during test collection, and patch 0004 tries to allocate pinned memory for CPU tensors. I used the two prior CPU compatibility shims only in the scratch prefixes where needed, and left the recipe repository and RC branch untouched. The reported 50 are the failures after those two accommodations.

The focused pytest runs used `-q -rfs --tb=short -p no:cacheprovider` with the 50 original node IDs and JUnit XML. Prefix 0 passed all 50. The first failures appeared at prefixes 2, 4, 6, 9 and 10. Prefixes 10 through 28 had the same 50 failing cases. Raw logs and XML are in this Codex Cloud task’s `/tmp/hibana-task2/prefix-*.log` and `/tmp/hibana-task2/prefix-*.xml`.

| First patch | Cause | Tests | Verdict |
|---|---|---:|---|
| 0002 | Vision setting access | 1 | Real bug |
| 0004 | Warm-up fixture | 10 | Test out of date |
| 0006 | Reasoning-close token fixtures | 12 | Test out of date |
| 0009 | Torch extension loader mocks | 2 | Test out of date |
| 0010 | Streaming request mocks | 25 | Test out of date |

## 0002 Vision setting access

**Real bug.** The setting audit first finds a direct HIBANA environment read in `hibana/model/flashnext/vision.py`. The engine setting contract requires those reads to go through EngineConfig. Later patches add other offenders to this same assertion.

| Test case | First observed error |
|---|---|
| `test_engine_config.py::test_no_module_reads_hibana_variables_at_import` | AssertionError: assert ['model/flashnext/vision.py'] == [] |

## 0004 Warm-up fixture

**Test out of date.** The new optional long prefill warm-up checks `max_context`, which the real executor sets in its constructor. The lightweight WarmupExecutor fixture built by the test does not implement that field.

| Test case | First observed error |
|---|---|
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[False-1]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[False-2]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[False-4]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[False-8]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[False-16]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[True-1]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[True-2]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[True-4]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[True-8]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |
| `test_executor_warmup.py::test_warmup_respects_decode_capacity_and_releases_all_requests[True-16]` | AttributeError: 'WarmupExecutor' object has no attribute 'max_context' |

## 0006 Reasoning-close token fixtures

**Test out of date.** The recipe intentionally closes reasoning only at the real close token. The parser fixtures send decoded text without close offsets. The fake-tokenizer API fixtures spell the tag using ordinary tokens. Those inputs no longer close the reasoning block. The logging patch later masks the three stream-event assertions with a missing finish_reason error.

| Test case | First observed error |
|---|---|
| `test_messages_api.py::test_thinking_switch[thinking0-None-True]` | AssertionError: the expected text block (Hi.) remains in the thinking block. |
| `test_messages_api.py::test_thinking_switch[thinking1-None-True]` | AssertionError: the expected text block (Hi.) remains in the thinking block. |
| `test_messages_api.py::test_thinking_switch[None-None-True]` | AssertionError: the expected text block (Hi.) remains in the thinking block. |
| `test_messages_api.py::test_thinking_switch[thinking5-kwargs5-True]` | AssertionError: the expected text block (Hi.) remains in the thinking block. |
| `test_messages_api.py::test_stream_event_sequence[1]` | AssertionError: stream events differ because the synthetic close is not recognized. At the full RC, logging raises AttributeError for missing finish_reason before this assertion. |
| `test_messages_api.py::test_stream_event_sequence[4]` | AssertionError: stream events differ because the synthetic close is not recognized. At the full RC, logging raises AttributeError for missing finish_reason before this assertion. |
| `test_messages_api.py::test_stream_event_sequence[1000]` | AssertionError: stream events differ because the synthetic close is not recognized. At the full RC, logging raises AttributeError for missing finish_reason before this assertion. |
| `test_parsers.py::test_reasoning_split_streaming_with_split_tag` | AssertionError: literal </think> and the answer stay in reasoning without a close-token offset. |
| `test_parsers.py::test_reasoning_explicit_start_tag` | AssertionError: literal </think> and the answer stay in reasoning without a close-token offset. |
| `test_parsers.py::test_tool_call_drafted_in_closed_reasoning_stays_reasoning[1]` | AssertionError: the unmarked close does not release the held draft call as reasoning. At finish the call is emitted as content. |
| `test_parsers.py::test_tool_call_drafted_in_closed_reasoning_stays_reasoning[3]` | AssertionError: the unmarked close does not release the held draft call as reasoning. At finish the call is emitted as content. |
| `test_parsers.py::test_tool_call_drafted_in_closed_reasoning_stays_reasoning[1000]` | AssertionError: the unmarked close does not release the held draft call as reasoning. At finish the call is emitted as content. |

## 0009 Torch extension loader mocks

**Test out of date.** The lock recovery wrapper invokes Torch extension load with the name as a positional argument, which its real signature accepts. The two mocked loaders accept only keyword arguments. The failure is in the test double signature and can also occur on a GPU host running this unit suite.

| Test case | First observed error |
|---|---|
| `test_iq2_moe.py::test_jit_cache_includes_shared_codec_bytes` | TypeError: test_jit_cache_includes_shared_codec_bytes.<locals>.<lambda>() takes 0 positional arguments but 1 was given |
| `test_w3_pack.py::test_kernel_cache_tracks_source_content_across_image_rollbacks` | TypeError: test_kernel_cache_tracks_source_content_across_image_rollbacks.<locals>.<lambda>() takes 0 positional arguments but 1 was given |

## 0010 Streaming request mocks

**Test out of date.** Request logging reads `ticket.req.finish_reason` during stream cleanup. The real Request defines the field with an empty default. The SimpleNamespace test tickets have no such field. These 25 cases passed before the logging wrapper arrived.

| Test case | First observed error |
|---|---|
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[None-controls0-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[None-controls1-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[None-controls2-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[None-controls3-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[tools1-controls0-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[tools1-controls1-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[tools1-controls2-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_chat_controls.py::test_unconstrained_chat_still_submits_and_returns_output[tools1-controls3-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_completion_reports_exact_ids_and_usage[False-False-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_completion_reports_exact_ids_and_usage[False-True-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_completion_reports_exact_ids_and_usage[True-False-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_completion_reports_exact_ids_and_usage[True-True-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_chat_usage_reports_cached_prompt_tokens[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_completion_reporting.py::test_streamed_chat_keeps_text_before_a_call_in_the_same_update` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_media_in_a_tool_result_becomes_a_note[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_engine_failure_mid_stream_sends_an_error_event` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_stop_reasons[Hello.-stop-end_turn-None-fields0-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_stop_reasons[Hello there-length-max_tokens-None-fields1-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_stop_reasons[alpha END beta-stop-stop_sequence-END-fields2-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_stop_reasons[Checking.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>-stop-tool_use-None-fields3-True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_whitespace_only_output_has_no_blocks` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_client_disconnect_cancels_the_request[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_tool_call_in_unclosed_thinking_is_a_tool_use[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_messages_api.py::test_chat_tool_call_in_unclosed_reasoning_is_a_tool_call[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |
| `test_refusal_guard.py::test_chat_stop_and_opt_out[True]` | AttributeError: 'types.SimpleNamespace' object has no attribute 'finish_reason' |

## Outside the 50

- Patch 0005 causes a CPU-only collection error when MTP imports FlashInfer through Flash-Next attention.
- Patch 0004 causes a CPU-only Torch error when the speculative host path requests CUDA-pinned storage for CPU tensors.
- The existing fork port contains accommodations for those two CPU-only blockers. This triage made no fixes for the 50 failures.
