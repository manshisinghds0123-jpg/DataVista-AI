"""Safe JSON serialization for NumPy, Pandas, Datetime, and NaN/Inf values."""

from __future__ import annotations

import datetime as dt
import json
import math
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
from flask.json.provider import DefaultJSONProvider


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert scientific Python types into strict RFC-8259 JSON types."""
    if value is None:
        return None

    # Handle pandas NA / NaT cleanly
    if value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, bool):
        return value

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (int, np.integer)):
        return int(value)

    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval

    if isinstance(value, Decimal):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return fval

    if isinstance(value, (pd.Timestamp, dt.datetime)):
        if pd.isna(value):
            return None
        return value.isoformat()

    if isinstance(value, dt.date):
        return value.isoformat()

    if isinstance(value, (pd.Timedelta, dt.timedelta)):
        return str(value)

    if isinstance(value, np.ndarray):
        return [sanitize_for_json(v) for v in value.tolist()]

    if isinstance(value, pd.Series):
        return [sanitize_for_json(v) for v in value.tolist()]

    if isinstance(value, pd.Index):
        return [sanitize_for_json(v) for v in value.tolist()]

    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [sanitize_for_json(v) for v in value]

    # Catch-all for any pandas scalar missing value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    return value


class DataVistaJSONProvider(DefaultJSONProvider):
    """Flask JSON provider that safely serializes scientific & datetime objects."""

    def dumps(self, obj: Any, **kwargs: Any) -> str:
        kwargs.setdefault("allow_nan", False)
        return json.dumps(sanitize_for_json(obj), **kwargs)

    def loads(self, s: str | bytes, **kwargs: Any) -> Any:
        return json.loads(s, **kwargs)
