# MCP Tools Reference (`kvhawk` v2.6.0)

Source: `src/kvhawk/mcp_server.py`. Start with `kvhawk run` (stdio) or `python -m kvhawk.mcp_server`.

## Native instructions & prompts

- `initialize` returns `instructions` (`MCP_INSTRUCTIONS`): locate with search/brief before grep, impact + tests before finishing, remember/recall, handoff/pickup. Capabilities: `tools`, `prompts`.
- `prompts/list` / `prompts/get` expose (names exactly as served; clients typically show them as slash commands such as `/kvhawk:brief`):

| Prompt | Arguments |
| :-- | :-- |
| `kvhawk_brief` | `query` (required), `max_tokens` (default 600) |
| `kvhawk_impact` | `base_ref` (default HEAD) |
| `kvhawk_handoff` | `note` |
| `kvhawk_pickup` | none |
| `kvhawk_onboard` | none |

## Profiles (`--profile`)

| Profile | Surface |
| :-- | :-- |
| `agent` (default) | Slim set: search, graph, read, impact, status, plus Chief-of-Staff tools (brief, preflight, select_tests, remember, recall, forget, handoff, pickup) unless `--no-chief-of-staff`. |
| `daily` | Lean daily driver: `kvhawk_search`, `kvhawk_graph`, `kvhawk_read`, `kvhawk_brief`, `kvhawk_impact`, `kvhawk_select_tests`, `kvhawk_preflight`, `kvhawk_remember`, `kvhawk_recall`, `kvhawk_handoff`, `kvhawk_pickup`, `kvhawk_status`. |
| `full` | Everything (`TOOLS_SPEC`); `--admin-tools` is a shortcut. |

## `_kvhawk_savings`

`kvhawk_search`, `kvhawk_brief` and `kvhawk_read` results carry `_kvhawk_savings` (returned vs. baseline estimated tokens, saved). `kvhawk_status`/`kvhawk_stats` add `session_savings` with cumulative totals and `calls`.

## Daily tools

| Tool | Parameters (default) | Required |
| :-- | :-- | :-- |
| `kvhawk_search` | `query`, `top_k` (8), `namespace`, `namespaces`, `expand_graph` (true), `strategy` (auto; locate/brief/select), `path_glob`, `exclude_glob`, `include_tests`, `ast_kind`, `max_tokens`, `rerank` | `query` |
| `kvhawk_graph` | `block_id`, `symbol`, `rel_path`, `direction` (both), `depth` (1), `max_nodes` (16), `namespace`, `namespaces`, `include_text` (false) | none |
| `kvhawk_read` | `rel_path`, `line_start` (1), `line_end` (start+119, max 400 lines), `namespace`, `namespaces` | `rel_path` |
| `kvhawk_brief` | `task`, `max_tokens` (600), `top_k` (8), `include_snippets` (true), `session_id`, `upstream_local_url`, `query` (legacy), `page_blocks` (8), `max_new_tokens` (128), `namespace`, `namespaces`, `expand_graph` (false) | none |
| `kvhawk_impact` | `base_ref`, `changed_files`, `symbols`, `diff_text`, `depth` (2), `max_nodes` (32), `namespace`, `namespaces`, ... | none |
| `kvhawk_select_tests` | `changed_files`, `symbols`, `diff_text`, `max_tests` (8) | none |
| `kvhawk_preflight` | `diff_text`, `changed_files`, `max_tests` (6) | none |
| `kvhawk_remember` | `fact`, `tags`, `key` | `fact` |
| `kvhawk_recall` | `query` (""), `tags`, `top_k` (10) | none |
| `kvhawk_forget` | `key` | `key` |
| `kvhawk_handoff` | `from_agent`, `to_agent`, `task`, `kvimage_sha`, `kvlayer_ids`, `pinned_blocks`, `model_weight_sha`, `l8_hop_b64`, `note` | `from_agent`, `to_agent`, `task` |
| `kvhawk_pickup` | `agent_id`, `agent_model_sha`, `consume` (true), `include_snippets` (true), `max_tokens` (500) | `agent_id` |
| `kvhawk_status` | `verbose` (false) | none |

`kvhawk_impact` has further optional parameters not listed here; see its `inputSchema` in `mcp_server.py`.
