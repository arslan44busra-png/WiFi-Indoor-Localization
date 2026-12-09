import pytest
from src.validation import validate_rssi

@pytest.mark.parametrize("values",[[-50]*7,[-120]+[-40]*6,[-119.9]*7])
def test_valid(values): assert validate_rssi(values)[0]

@pytest.mark.parametrize("values",[[None]*7,["abc"]+[-40]*6,[1]+[-40]*6,[float('nan')]+[-40]*6,[float('inf')]+[-40]*6,[-121]+[-40]*6,[0]+[-40]*6,[-40]*6])
def test_invalid(values): assert not validate_rssi(values)[0]
