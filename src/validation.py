"""User-facing RSSI input validation."""
import math
from .config import FEATURES

def validate_rssi(values):
    if values is None or len(values) != len(FEATURES):
        return False, "Yedi WiFi sinyal değeri girilmelidir."
    parsed = []
    for index, value in enumerate(values, 1):
        label = f"WiFi {index}"
        if value is None or (isinstance(value, str) and not value.strip()):
            return False, f"{label} alanına geçerli bir sayısal değer giriniz."
        try:
            number = float(value)
        except (TypeError, ValueError):
            return False, f"{label} alanına geçerli bir sayısal değer giriniz."
        if not math.isfinite(number):
            return False, f"{label} değeri sonlu bir sayı olmalıdır."
        if number >= 0 or number < -120:
            return False, f"{label} sinyal gücü -120 ile 0 dBm arasında, 0 hariç, olmalıdır."
        parsed.append(number)
    return True, parsed
