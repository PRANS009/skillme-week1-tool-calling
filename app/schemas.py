"""Provider-neutral JSON schema for the registered tool."""
ORDER_STATUS_TOOL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "order_id": {
            "type": "string",
            "description": "The order ID supplied by the user, for example A123.",
        }
    },
    "required": ["order_id"],
}

TOOL_NAME = "lookup_order_status"
TOOL_DESCRIPTION = (
    "Look up the current status and estimated delivery information for a "
    "fictional order using its order ID. Use this tool when the user asks "
    "about a specific order. Never guess order details."
)
