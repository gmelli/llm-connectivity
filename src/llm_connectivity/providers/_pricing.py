"""Price lookup shared by the provider adapters."""

import re
from typing import Optional, TypeVar

Price = TypeVar("Price")


def find_price(prices: dict[str, Price], model: str) -> Optional[Price]:
    """Find the price of a model.

    Args:
        prices: Price per model name
        model: Model name, possibly with a path ("models/...") or a version
            ("-2024-07-18", "-20240229", "-001")

    Returns:
        The price, or None if the model is not listed. A similar name does not count:
        "gpt-4o-mini" and "gpt-4.1" cost something else than "gpt-4o" and "gpt-4".
    """
    name = model.rsplit("/", 1)[-1]
    if name in prices:
        return prices[name]
    return prices.get(re.sub(r"-(\d{4}-\d{2}-\d{2}|\d{3,8})$", "", name))
