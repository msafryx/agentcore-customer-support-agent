"""List the MCP tools exposed by your AgentCore Gateway (NONE authorizer).

Usage (from starter/):
    uv run python check_gateway.py https://<alias>.gateway.bedrock-agentcore.us-east-1.amazonaws.com/mcp

Expected: six tools, e.g. order_tracker___get_order ... refund_processor___initiate_refund
"""
import sys

from mcp.client.streamable_http import streamable_http_client
from strands.tools.mcp.mcp_client import MCPClient


def main() -> int:
    if len(sys.argv) != 2 or not sys.argv[1].endswith("/mcp"):
        print(__doc__)
        return 1
    url = sys.argv[1]
    client = MCPClient(lambda: streamable_http_client(url))
    with client:
        tools = client.list_tools_sync()
        print(f"{len(tools)} tools found on the Gateway:")
        for t in tools:
            print(" -", t.tool_name)
        # Call one tool of each kind so you can see real responses.
        names = [t.tool_name for t in tools]
        order_tool = next((n for n in names if n.endswith("get_order")), None)
        if order_tool:
            r = client.call_tool_sync("check-1", order_tool, {"order_id": "ORD-001"})
            print(f"\n{order_tool}(ORD-001) ->", r["content"])
        status_tool = next((n for n in names if n.endswith("check_refund_status")), None)
        if status_tool:
            r = client.call_tool_sync("check-2", status_tool, {"refund_id": "REF-TEST"})
            print(f"\n{status_tool}(REF-TEST) ->", r["content"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
