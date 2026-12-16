import json
from datetime import datetime

from .physics import acceleration_from_phase
from .statistics import combine_errors, odd, z_score


def analyze(data):
    plus = float(data["phi_plus"])
    minus = float(data["phi_minus"])
    std_plus = float(data.get("standard_plus", 0.0))
    std_minus = float(data.get("standard_minus", 0.0))
    sigma_stat = float(data["sigma_stat"])
    T = float(data["T_free"])

    measured_odd = odd(plus, minus)
    standard_odd = odd(std_plus, std_minus)
    residual = measured_odd - standard_odd

    sigma_total = combine_errors(
        sigma_stat,
        float(data.get("sigma_laser", 0.0)),
        float(data.get("sigma_magnetic", 0.0)),
        float(data.get("sigma_rotation", 0.0)),
        float(data.get("sigma_gradient", 0.0))
    )

    Z = z_score(residual, sigma_total)
    accel = acceleration_from_phase(residual, T)
    accel_err = acceleration_from_phase(sigma_total, T)

    return {
        "timestamp": datetime.now().isoformat(),
        "measured_odd_phase": measured_odd,
        "standard_odd_phase": standard_odd,
        "residual_phase": residual,
        "total_phase_error": sigma_total,
        "Z": Z,
        "equivalent_acceleration": accel,
        "acceleration_error": accel_err,
        "null_consistent_2sigma": bool(abs(Z) < 2),
        "candidate_anomaly_5sigma": bool(abs(Z) >= 5)
    }

if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python3 -m core.analysis measurement.json")
        raise SystemExit(1)

    with open(sys.argv[1]) as f:
        data = json.load(f)

    result = analyze(data)
    print(json.dumps(result, indent=2))
