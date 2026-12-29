"""Registered business tools. Data is fictional and for demonstration only."""
from typing import Any

_ORDERS: dict[str, dict[str, str]] = {
    "A123": {"customer": "Rahul Sharma", "status": "Shipped", "estimated_delivery": "2026-12-30"},
    "A124": {"customer": "Priya Nair", "status": "Processing", "estimated_delivery": "2027-01-02"},
    "A125": {"customer": "Aarav Mehta", "status": "Out for delivery", "estimated_delivery": "2026-12-29"},
    "A126": {"customer": "Ananya Rao", "status": "Delivered", "estimated_delivery": "2026-12-27"},
    "A127": {"customer": "Kabir Singh", "status": "Packed", "estimated_delivery": "2027-01-03"},
    "A128": {"customer": "Meera Iyer", "status": "Shipped", "estimated_delivery": "2026-12-31"},
}


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the status and estimated delivery of a fictional order."""
    if not isinstance(order_id, str) or not order_id.strip():
        return {"success": False, "order_id": "", "error": "Invalid order ID"}
    normalized_id = order_id.strip().upper()
    if len(normalized_id) > 20:
        return {"success": False, "order_id": normalized_id, "error": "Invalid order ID"}
    order = _ORDERS.get(normalized_id)
    if order is None:
        return {"success": False, "order_id": normalized_id, "error": "Order not found"}
    return {"success": True, "order_id": normalized_id, **order}
