from app.tools import lookup_order_status


def test_known_order_a123():
    result = lookup_order_status("A123")
    assert result == {"success": True, "order_id": "A123", "customer": "Rahul Sharma",
                      "status": "Shipped", "estimated_delivery": "2026-12-30"}


def test_known_order_a124():
    assert lookup_order_status("A124")["customer"] == "Priya Nair"


def test_unknown_order():
    assert lookup_order_status("A999") == {"success": False, "order_id": "A999", "error": "Order not found"}


def test_lowercase_is_normalized():
    assert lookup_order_status("a123") == lookup_order_status("A123")


def test_empty_or_invalid_ids():
    assert lookup_order_status("")["error"] == "Invalid order ID"
    assert lookup_order_status("   ")["success"] is False
    assert lookup_order_status(None)["success"] is False
    assert lookup_order_status("A" * 21)["error"] == "Invalid order ID"


def test_structured_response_for_every_sample_order():
    for order_id in ("A123", "A124", "A125", "A126", "A127", "A128"):
        result = lookup_order_status(order_id)
        assert result["success"] is True
        assert {"order_id", "customer", "status", "estimated_delivery"} <= result.keys()
