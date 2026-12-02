# AI Customer Support Agent (Amazon Bedrock AgentCore + Strands)

Udacity project submission. A customer support agent deployed to Amazon Bedrock AgentCore Runtime that tracks orders and processes refunds through an AgentCore Gateway (MCP), answers product and policy questions from a Bedrock Knowledge Base, remembers customers across sessions with AgentCore Memory, calculates loyalty discounts in the AgentCore Code Interpreter, and browses live pages with the AgentCore Browser.

Model: `global.amazon.nova-2-lite-v1:0` · Region: `us-east-1`

## Files

| File | Purpose |
| --- | --- |
| `main.py` | Completed agent, all TODO 1-8 implemented |
| `reflection.md` | Written reflection (design decision, challenge, production consideration) |
| `screenshots/tests/` | Evidence for Tests 1-6 (Test 4 has both sessions) |
| `screenshots/setup/` | Setup checks, deploy, permissions, status |
| `setup_permissions.py` | Provided script that grants the runtime role KB, memory and browser access |
| `pyproject.toml` | Dependencies, with `strands-agents-tools` pinned below 0.9.0 (0.9.0 removed the browser tool) |
| `lambda/` | Provided Lambda functions and the refund tool schema |
| `product_catalog.txt` | Knowledge Base source document |
| `check_gateway.py` | Lists and calls the Gateway's MCP tools (used instead of the MCP Inspector web UI) |
| `diagnose.sh` | Checks the Knowledge Base, runtime logs and browser in one run |

## Rubric map (main.py)

| Rubric item | Where |
| --- | --- |
| `BedrockAgentCoreApp` at module level, async `@app.entrypoint invoke`, `app.run()` | TODO 1, TODO 8, bottom of file |
| `MCPClient` + `streamable_http_client`, Gateway tools added to tools list | TODO 8 |
| `@tool search_knowledge_base`: Retrieve API, chunks joined with `\n---\n`, `KB_ID` guard, docstring | TODO 6 |
| `get_namespaces` (`namespaceTemplates`, legacy `namespaces`) | TODO 4 |
| `MemoryHook(HookProvider)`: `register_hooks`, `retrieve_customer_context`, `save_support_interaction` / `create_event` | TODO 5 |
| `@tool calculate_loyalty_discount`: code string, `code_session(REGION).invoke("executeCode", ...)` with `clearContext=True`, tier-only fallback, returns `points_redeemed`, `tier_discount_pct`, `final_total`, `remaining_points` | TODO 7 |
| `AgentCoreBrowser(region=REGION)` added to tools, plus `read_web_page` (same AgentCore Browser via raw CDP, because Playwright's driver cannot start on the runtime image) | TODO 8 |

## Test results

| Test | Session(s) | Result |
| --- | --- | --- |
| 1 Order tracking | t1 | ORD-001 SHIPPED, UPS, TRK987654321, delivery Dec 4 2026 |
| 2 Refund | t2 | REF-TQQ2MAJS, approved, $139.99, 3-5 business days |
| 3 Knowledge Base | t3 | Platinum: free same-day shipping, 15% discount, priority support (from the KB) |
| 4 Memory | s-A, s-B | Session B recalled "Jane" and "concise responses" |
| 5 Loyalty discount | t5 | 4,000 points, 10% tier, final $99.00, 250 points remaining |
| 6 Browser | t6b | Live title: "Learn the Latest Tech Skills; Advance Your Career \| Udacity" |

## How to run

```bash
cd starter
uv sync --python 3.13            # in the Udacity VM: export UV_CACHE_DIR=$HOME/.cache/uv first
# fill GATEWAY_URL, KB_ID, REGION, MEMORY_ID in main.py
.venv/bin/agentcore configure --entrypoint main.py --name cs_support_agent \
  --deployment-type direct_code_deploy --runtime PYTHON_3_13 --disable-memory
.venv/bin/agentcore deploy
.venv/bin/python setup_permissions.py
.venv/bin/agentcore invoke '{"prompt": "Can you track order ORD-001?", "customer_id": "CUST-123", "session_id": "t1"}'
```

All AWS resources used for this project were deleted after testing.
