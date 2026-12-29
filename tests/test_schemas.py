from app.schemas import ORDER_STATUS_TOOL_SCHEMA, TOOL_DESCRIPTION, TOOL_NAME


def test_tool_schema_name_and_description():
    assert TOOL_NAME == "lookup_order_status"
    assert "status" in TOOL_DESCRIPTION.lower()


def test_tool_schema_requires_order_id():
    assert ORDER_STATUS_TOOL_SCHEMA["type"] == "object"
    assert ORDER_STATUS_TOOL_SCHEMA["properties"]["order_id"]["type"] == "string"
    assert ORDER_STATUS_TOOL_SCHEMA["required"] == ["order_id"]
