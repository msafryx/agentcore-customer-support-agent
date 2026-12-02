"""
Customer Support AI Agent
=========================
Amazon Bedrock AgentCore + Strands customer support agent.

Capabilities:
  * Order tracking and refunds through AgentCore Gateway (MCP)
  * Product / policy answers from a Bedrock Knowledge Base (RAG)
  * Cross-session memory with AgentCore Memory (MemoryHook)
  * Exact loyalty discount maths in the AgentCore Code Interpreter
  * Live web browsing with the AgentCore Browser tool

Run locally (after filling in config values):
  uv run main.py '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'

Deploy to AgentCore:
  agentcore deploy

Invoke deployed agent:
  agentcore invoke '{"prompt": "Hello", "customer_id": "CUST-123", "session_id": "s1"}'
"""

# ── Imports ───────────────────────────────────────────────────────────────────
# These imports are provided. Do not remove them.
from strands import Agent, tool
from bedrock_agentcore.runtime import BedrockAgentCoreApp
from bedrock_agentcore.memory import MemoryClient
from strands.models import BedrockModel
from strands.tools.mcp.mcp_client import MCPClient
from mcp.client.streamable_http import streamable_http_client
import argparse, json
import os, asyncio, boto3
from strands.hooks import (
    HookProvider, AfterInvocationEvent, HookRegistry, MessageAddedEvent,
)
import logging
import uuid
from typing import Dict
from bedrock_agentcore.tools.code_interpreter_client import code_session
from strands_tools.browser import AgentCoreBrowser


logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("CSAI_Agent")

# ── TODO 1 — App Initialisation ───────────────────────────────────────────────
# One BedrockAgentCoreApp per deployment. It provides the HTTP server that
# AgentCore Runtime calls (/invocations and /ping).
app = BedrockAgentCoreApp()


# Suppress interactive tool-consent prompts (required in headless deployments).
os.environ["BYPASS_TOOL_CONSENT"] = "true"

# Browser fix for AgentCore Runtime (direct code deploy):
# Playwright's bundled Node.js needs libatomic.so.1, which the runtime image
# lacks, so the browser tool failed with "connection closed". The
# nodejs-wheel-binaries package ships a Node.js build without that dependency;
# point Playwright at it before the browser tool starts its driver.
try:
    import nodejs_wheel
    _node_path = os.path.join(os.path.dirname(nodejs_wheel.__file__), "bin", "node")
    if os.path.exists(_node_path):
        os.environ.setdefault("PLAYWRIGHT_NODEJS_PATH", _node_path)
except ImportError:
    logger.warning("nodejs-wheel-binaries not installed; using Playwright's bundled Node.js")


# ── TODO 2 — Configuration ────────────────────────────────────────────────────
# Replace the four values below with the ones you copied from the console.
# They must stay plain string literals: setup_permissions.py reads them from
# this file as text.
#
# GATEWAY_URL: https://<alias>.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp
# KB_ID:       10-character ID from the Knowledge Base page
# MEMORY_ID:   e.g. CustomerSupportMemory-AbCdEf1234
GATEWAY_URL = "https://REPLACE-ME.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp"
KB_ID       = "REPLACEME0"
REGION      = "us-east-1"
MEMORY_ID   = "CustomerSupportMemory-REPLACEME0"


# ── TODO 3 — Model and Clients ────────────────────────────────────────────────
# Amazon Nova 2 Lite, called through its global cross-region inference profile.
model_id = "global.amazon.nova-2-lite-v1:0"

model = BedrockModel(model_id=model_id, region_name=REGION)

memory_client = MemoryClient(region_name=REGION)

_bedrock_runtime = boto3.client("bedrock-agent-runtime", region_name=REGION)


SYSTEM_PROMPT = """You are a friendly, accurate customer support agent for an online store.

Use your tools instead of guessing:
- Order status, tracking, customer profile and order history: use the order tools
  from the Gateway (get_order, get_customer_orders, get_customer).
- Refunds, refund status and return labels: use the refund tools from the Gateway
  (initiate_refund, check_refund_status, get_return_label). When starting a refund,
  send the order_id, a short reason and, when known, the order amount.
- Products, return and refund policies, warranties, loyalty tiers and benefits:
  call search_knowledge_base and answer only from what it returns.
- Any loyalty discount or points calculation: call calculate_loyalty_discount and
  report points_redeemed, tier_discount_pct, final_total and remaining_points exactly.
- Live web pages: use the browser tool. First init_session with a session_name of
  at least 10 characters (for example "support-browser-1"), then navigate to the URL,
  read the title with evaluate("document.title") or get_text, then close the session.

If a "Customer Context" block appears before the customer's message, it holds what
you remember about this customer from earlier sessions. Use it naturally (for
example, greet them by name and follow their stated preferences).

Quote IDs, tracking numbers, dates and amounts exactly as the tools return them.
Never invent order data. If a tool fails, say so briefly and suggest a next step."""


# ── TODO 4 — Namespace Helper ─────────────────────────────────────────────────
def get_namespaces(mem_client: MemoryClient, memory_id: str) -> Dict:
    """Return a dict mapping strategy type → namespace template string.

    Example:
        {"SEMANTIC": "cs_agent/{actorId}/facts",
         "USER_PREFERENCE": "cs_agent/{actorId}/preferences"}
    """
    strategies = mem_client.get_memory_strategies(memory_id)
    namespaces: Dict[str, str] = {}
    for strategy in strategies:
        strategy_type = strategy.get("type") or strategy.get("memoryStrategyType")
        # Current API returns "namespaceTemplates"; older responses use "namespaces".
        templates = strategy.get("namespaceTemplates") or strategy.get("namespaces") or []
        if strategy_type and templates:
            namespaces[strategy_type] = templates[0]
    return namespaces


# ── TODO 5 — Memory Hook ──────────────────────────────────────────────────────
def _is_plain_text_message(message: dict, role: str) -> bool:
    """True when the message has the given role and is ordinary text,
    not a tool call or a tool result."""
    if message.get("role") != role:
        return False
    content = message.get("content") or []
    if not content:
        return False
    if any("toolResult" in block or "toolUse" in block for block in content):
        return False
    return any("text" in block for block in content)


def _message_text(message: dict) -> str:
    """Join all text blocks of a message into one string."""
    return "\n".join(
        block["text"] for block in message.get("content", []) if "text" in block
    ).strip()


class MemoryHook(HookProvider):
    """Long-term memory hook for the customer support agent."""

    def __init__(
        self,
        actor_id: str,
        session_id: str,
        memory_client: MemoryClient,
        memory_id: str,
    ):
        self.actor_id = actor_id
        self.session_id = session_id
        self.memory_client = memory_client
        self.memory_id = memory_id
        self.namespaces = get_namespaces(memory_client, memory_id)

    def _resolve(self, template: str) -> str:
        """Fill the {actorId} / {sessionId} placeholders of a namespace template."""
        return template.replace("{actorId}", self.actor_id).replace(
            "{sessionId}", self.session_id
        )

    def retrieve_customer_context(self, event: MessageAddedEvent):
        """Retrieve relevant memories and prepend them to the user message."""
        messages = event.agent.messages
        if not messages:
            return
        last = messages[-1]
        # Only act on the customer's own text, never on tool results.
        if not _is_plain_text_message(last, "user"):
            return
        # Do not prepend twice if the hook fires again for the same message.
        user_query = _message_text(last)
        if not user_query or user_query.startswith("Customer Context:"):
            return

        context_lines = []
        for strategy_type, template in self.namespaces.items():
            namespace = self._resolve(template)
            try:
                memories = self.memory_client.retrieve_memories(
                    memory_id=self.memory_id,
                    namespace=namespace,
                    query=user_query,
                    top_k=5,
                )
            except Exception as e:  # memory must never break the conversation
                logger.warning("Memory retrieval failed for %s: %s", namespace, e)
                continue
            for memory in memories or []:
                text = (memory.get("content") or {}).get("text", "").strip()
                if text:
                    context_lines.append(f"[{strategy_type}] {text}")

        if context_lines:
            memory_block = "\n".join(context_lines)
            for block in last["content"]:
                if "text" in block:
                    block["text"] = f"Customer Context:\n{memory_block}\n\n{block['text']}"
                    break

    def save_support_interaction(self, event: AfterInvocationEvent):
        """Save the completed turn to memory after the agent responds."""
        messages = event.agent.messages
        customer_query = ""
        agent_response = ""
        # Walk backwards: the newest assistant text first, then the user text before it.
        for message in reversed(messages):
            if not agent_response and _is_plain_text_message(message, "assistant"):
                agent_response = _message_text(message)
            elif agent_response and _is_plain_text_message(message, "user"):
                customer_query = _message_text(message)
                break

        if not (customer_query and agent_response):
            return

        # Store the customer's original words, not the injected memory block.
        if customer_query.startswith("Customer Context:"):
            customer_query = customer_query.split("\n\n", 1)[-1]

        try:
            self.memory_client.create_event(
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                messages=[(customer_query, "USER"), (agent_response, "ASSISTANT")],
            )
        except Exception as e:
            logger.warning("Saving memory event failed: %s", e)

    def register_hooks(self, registry: HookRegistry) -> None:  # type: ignore
        """Register both memory callbacks."""
        registry.add_callback(MessageAddedEvent, self.retrieve_customer_context)
        registry.add_callback(AfterInvocationEvent, self.save_support_interaction)


# ── TODO 6 — Knowledge Base Tool ─────────────────────────────────────────────
@tool
def search_knowledge_base(query: str) -> str:
    """
    Search the Amazon product catalog and support knowledge base.
    Use this for product specifications, return policies, warranty
    information, loyalty program details, and order status definitions.

    Args:
        query: The question or topic to search for

    Returns:
        Relevant information retrieved from the knowledge base
    """
    # Guard clause: a clear message instead of an AWS error when KB_ID is unset.
    if not KB_ID or KB_ID.startswith("<") or KB_ID == "REPLACEME0":
        return "Knowledge base not configured. Set KB_ID in main.py to your Knowledge Base ID."

    try:
        resp = _bedrock_runtime.retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
        )
    except Exception as e:
        logger.error("Knowledge Base retrieve failed: %s", e)
        return f"Knowledge base search failed: {e}"

    results = resp.get("retrievalResults", [])
    if not results:
        return f"No information found in the knowledge base for: {query}"

    chunks = [
        r["content"]["text"].strip()
        for r in results
        if r.get("content", {}).get("text", "").strip()
    ]
    if not chunks:
        return f"No information found in the knowledge base for: {query}"
    return "\n---\n".join(chunks)


# ── TODO 7 — Loyalty Discount Tool (Code Interpreter) ────────────────────────
TIER_RATES = {"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}


@tool
def calculate_loyalty_discount(
    loyalty_points: int,
    tier: str,
    order_total: float,
    product_category: str = "standard",
) -> str:
    """
    Calculate the loyalty discount for a customer order using the
    AgentCore Code Interpreter. Runs exact arithmetic in a secure sandbox.
    Call this whenever a customer asks how much they will pay or save
    using loyalty points or their membership tier.

    Args:
        loyalty_points:   Customer's current points balance
        tier:             Customer tier — Silver, Gold, or Platinum
        order_total:      Order total in USD
        product_category: standard, device, or fresh

    Returns:
        Full discount breakdown and final price
    """
    tier = str(tier).strip().capitalize()
    product_category = str(product_category).strip().lower()
    loyalty_points = int(loyalty_points)
    order_total = float(order_total)

    # Self-contained program: the sandbox shares no state with this process,
    # so every business rule is written into the string itself.
    code = f"""
import json, math

loyalty_points   = {loyalty_points}
tier             = {tier!r}
order_total      = {order_total}
product_category = {product_category!r}

earn_rates = {{"standard": 1, "device": 2, "fresh": 5}}          # points per $1
tier_rates = {{"Silver": 0.00, "Gold": 0.10, "Platinum": 0.15}}  # tier discount
POINTS_PER_DOLLAR = 100   # 100 points = $1
MIN_REDEMPTION    = 500   # redeem in blocks of 500
MAX_POINTS_SHARE  = 0.50  # points can cover at most 50% of the order

# 1) Points redemption: floor to a multiple of 500, capped at 50% of the order.
cap_points      = int(order_total * MAX_POINTS_SHARE * POINTS_PER_DOLLAR)
redeemable      = min(loyalty_points, cap_points)
points_redeemed = (redeemable // MIN_REDEMPTION) * MIN_REDEMPTION
points_discount = round(points_redeemed / POINTS_PER_DOLLAR, 2)
subtotal_after_points = round(order_total - points_discount, 2)

# 2) Tier discount, applied to the subtotal after points.
tier_rate     = tier_rates.get(tier, 0.0)
tier_discount = round(subtotal_after_points * tier_rate, 2)
final_total   = round(subtotal_after_points - tier_discount, 2)

# 3) Savings, points earned on what is actually paid, and the balance left.
total_savings    = round(order_total - final_total, 2)
earn_rate        = earn_rates.get(product_category, 1)
points_earned    = int(math.floor(final_total * earn_rate))
remaining_points = loyalty_points - points_redeemed

print(json.dumps({{
    "tier": tier,
    "product_category": product_category,
    "order_total": round(order_total, 2),
    "points_redeemed": points_redeemed,
    "points_discount": points_discount,
    "subtotal_after_points": subtotal_after_points,
    "tier_discount_pct": int(round(tier_rate * 100)),
    "tier_discount": tier_discount,
    "final_total": final_total,
    "total_savings": total_savings,
    "points_earned": points_earned,
    "remaining_points": remaining_points,
    "balance_after_order": remaining_points + points_earned,
    "calculated_by": "AgentCore Code Interpreter",
}}))
"""

    try:
        with code_session(REGION) as client:
            response = client.invoke(
                "executeCode",
                {"code": code, "language": "python", "clearContext": True},
            )
            for event in response["stream"]:
                if "result" not in event:
                    continue
                result = event["result"]
                if result.get("isError"):
                    raise RuntimeError(json.dumps(result))
                # Prefer the program's stdout (our JSON dict) when available.
                stdout = (result.get("structuredContent") or {}).get("stdout", "")
                if not stdout:
                    stdout = "".join(
                        c.get("text", "") for c in result.get("content", [])
                        if c.get("type") == "text"
                    )
                try:
                    return json.dumps(json.loads(stdout.strip()))
                except (ValueError, TypeError):
                    return json.dumps(result)
        raise RuntimeError("Code Interpreter returned no result event")

    except Exception as e:
        # Fallback: tier discount only (no points redemption) if the sandbox
        # is unavailable, so the customer still gets a correct partial answer.
        logger.warning("Code Interpreter unavailable, using fallback: %s", e)
        tier_rate = TIER_RATES.get(tier, 0.0)
        tier_discount = round(order_total * tier_rate, 2)
        final_total = round(order_total - tier_discount, 2)
        return json.dumps({
            "tier": tier,
            "order_total": round(order_total, 2),
            "points_redeemed": 0,
            "tier_discount_pct": int(round(tier_rate * 100)),
            "tier_discount": tier_discount,
            "final_total": final_total,
            "remaining_points": loyalty_points,
            "calculated_by": "fallback (tier discount only)",
            "note": f"Code Interpreter unavailable ({type(e).__name__}); "
                    "points were not redeemed.",
        })


# ── TODO 8 — Agent Entrypoint ─────────────────────────────────────────────────
def _response_text(result) -> str:
    """Return the text of the agent's final message."""
    message = getattr(result, "message", {}) or {}
    for block in message.get("content", []):
        if "text" in block and block["text"].strip():
            return block["text"]
    return str(result)


@app.entrypoint
async def invoke(payload, context=None):
    """
    Main handler called by AgentCore for every incoming request.

    Expected payload keys:
      prompt      (str, required) — the customer's message
      customer_id (str, optional) — unique customer identifier
      session_id  (str, optional) — session identifier; generated if absent
    """
    user_input = (payload or {}).get("prompt", "").strip()
    actor_id = (payload or {}).get("customer_id") or "anonymous"
    session_id = (payload or {}).get("session_id") or str(uuid.uuid4())

    if not user_input:
        return "Please include a 'prompt' in your request."

    try:
        memory_hook = MemoryHook(actor_id, session_id, memory_client, MEMORY_ID)
        agent_core_browser = AgentCoreBrowser(region=REGION)

        tools = [
            search_knowledge_base,
            calculate_loyalty_discount,
            agent_core_browser.browser,
        ]

        # The Gateway uses the NONE authorizer, so a plain streamable HTTP
        # connection is enough. Tools are only usable inside the `with` block.
        mcp_client = MCPClient(lambda: streamable_http_client(GATEWAY_URL))
        with mcp_client:
            gateway_tools = mcp_client.list_tools_sync()
            tools.extend(gateway_tools)

            agent = Agent(
                model=model,
                tools=tools,
                hooks=[memory_hook],
                system_prompt=SYSTEM_PROMPT,
            )
            result = await agent.invoke_async(user_input)

        return _response_text(result)

    except Exception as e:
        logger.exception("Agent invocation failed")
        return f"Sorry, something went wrong while handling your request: {e}"


# ── CLI entry point (do not modify) ──────────────────────────────────────────
def main():
    """Run one invocation from the command line for local testing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=str)
    args = parser.parse_args()
    response = asyncio.run(invoke(json.loads(args.payload)))
    print(response)


if __name__ == "__main__":
    app.run()
    # Uncomment the line below and comment app.run() for local CLI testing:
    # main()
