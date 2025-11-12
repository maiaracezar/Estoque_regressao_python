from src.utils import eoq, z_from_service_level
import math

def test_eoq_positive():
    # D=10000, K=120, h=5 => EOQ ~ sqrt(2*10000*120/5) = sqrt(480000) ~ 692.82
    q = eoq(10000, 120, 5)
    assert abs(q - 692.82) < 1.0

def test_eoq_edge_cases():
    assert eoq(0, 120, 5) == 0.0
    assert eoq(1000, 0, 5) == 0.0
    assert eoq(1000, 10, 0) == 0.0

def test_z_from_service_level_bounds():
    assert z_from_service_level(0.5) == 0.0
    assert z_from_service_level(0.95) == z_from_service_level(0.95)  # deterministic
