"""
Generate SUMO scenarios for train-pool and held-out tests.

Files are written to sumo/generated/<name>.rou.xml and <name>.sumocfg.
config.py auto-registers these .sumocfg files by scenario name.

Train pool:
  - train_rand_*: static, deduped, mirrored NS/EW demand profiles.
  - train_shift_*: real direction shifts, no no-op 600/600 -> 600/600 case.

Held-out tests:
  - test_reversal, test_burst, test_peak are not used by --train-pool.
"""
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "sumo", "generated")

HEADER = """<?xml version="1.0" encoding="UTF-8"?>
<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
        xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">

    <vTypeDistribution id="vietnam_traffic">
        <vType id="motorcycle" vClass="motorcycle" guiShape="motorcycle" accel="3.0" decel="4.5" length="2.5" minGap="1.0" maxSpeed="13.89" probability="0.65"/>
        <vType id="car"        vClass="passenger"  guiShape="passenger"  accel="2.6" decel="4.5" length="5.0" minGap="2.5" maxSpeed="13.89" probability="0.20"/>
        <vType id="bus"        vClass="bus"        guiShape="bus"        accel="1.2" decel="4.0" length="12.0" minGap="3.0" maxSpeed="11.11" probability="0.15"/>
    </vTypeDistribution>

    <route id="NS_straight" edges="north_in south_out"/>
    <route id="SN_straight" edges="south_in north_out"/>
    <route id="EW_straight" edges="east_in  west_out"/>
    <route id="WE_straight" edges="west_in  east_out"/>
    <route id="N_left" edges="north_in east_out"/>
    <route id="S_left" edges="south_in west_out"/>
    <route id="E_left" edges="east_in south_out"/>
    <route id="W_left" edges="west_in north_out"/>
    <route id="N_right" edges="north_in west_out"/>
    <route id="S_right" edges="south_in east_out"/>
    <route id="E_right" edges="east_in north_out"/>
    <route id="W_right" edges="west_in south_out"/>
"""

SUMOCFG = """<?xml version="1.0" encoding="UTF-8"?>
<configuration xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
               xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/sumoConfiguration.xsd">
    <input>
        <net-file         value="../map.net.xml"/>
        <route-files      value="{routes}"/>
        <additional-files value="../additional.add.xml"/>
    </input>
    <time><begin value="0"/><end value="3600"/><step-length value="1"/></time>
    <report><verbose value="true"/><no-step-log value="true"/></report>
</configuration>
"""

DIRS = {
    "NS": ("NS_straight", "N_left", "N_right"),
    "SN": ("SN_straight", "S_left", "S_right"),
    "EW": ("EW_straight", "E_left", "E_right"),
    "WE": ("WE_straight", "W_left", "W_right"),
}


def _flow(fid, route, begin, end, prob):
    return (
        f'    <flow id="{fid}" type="vietnam_traffic" route="{route}" '
        f'begin="{begin}" end="{end}" probability="{prob:.4f}" departLane="best"/>\n'
    )


def _bin_flows(bin_idx, begin, end, ns_per_dir, ew_per_dir, turn=(0.6, 0.2, 0.2)):
    """Build flows for one time bin."""
    out = ""
    p_straight, p_left, p_right = turn
    axis_demand = {
        "NS": ns_per_dir,
        "SN": ns_per_dir,
        "EW": ew_per_dir,
        "WE": ew_per_dir,
    }
    for direction, total in axis_demand.items():
        straight, left, right = DIRS[direction]
        out += _flow(f"f_{direction}_S_{bin_idx}", straight, begin, end, total * p_straight / 3600.0)
        out += _flow(f"f_{direction}_L_{bin_idx}", left, begin, end, total * p_left / 3600.0)
        out += _flow(f"f_{direction}_R_{bin_idx}", right, begin, end, total * p_right / 3600.0)
    return out


def write_scenario(name, bins):
    """bins: list of (begin, end, ns_per_dir, ew_per_dir[, turn_tuple])."""
    os.makedirs(OUT_DIR, exist_ok=True)
    body = HEADER + f"\n    <!-- scenario: {name} -->\n"
    for idx, row in enumerate(bins):
        if len(row) == 4:
            begin, end, ns, ew = row
            turn = (0.6, 0.2, 0.2)
        elif len(row) == 5:
            begin, end, ns, ew, turn = row
        else:
            raise ValueError(f"Invalid bin format for scenario {name}: {row}")
        body += _bin_flows(idx, begin, end, ns, ew, turn)
    body += "\n</routes>\n"

    route_file = f"{name}.rou.xml"
    with open(os.path.join(OUT_DIR, route_file), "w", encoding="utf-8") as f:
        f.write(body)
    with open(os.path.join(OUT_DIR, f"{name}.sumocfg"), "w", encoding="utf-8") as f:
        f.write(SUMOCFG.format(routes=route_file))


def gen_test_unseen():
    """Held-out dynamic patterns for evaluation, not train-pool."""
    write_scenario("test_reversal", [(0, 1800, 900, 150), (1800, 3600, 150, 900)])
    write_scenario(
        "test_burst",
        [
            (0, 600, 200, 200),
            (600, 900, 1000, 1000),
            (900, 1800, 200, 200),
            (1800, 2100, 1000, 1000),
            (2100, 3600, 200, 200),
        ],
    )
    write_scenario(
        "test_peak",
        [(0, 1200, 200, 200), (1200, 2400, 900, 900), (2400, 3600, 200, 200)],
    )


def gen_train_pool(n_rand=12, n_shift=4, seed=123):
    """Balanced static profiles plus real shifts for domain-randomized training."""
    rng = random.Random(seed)
    turn_profiles = [
        (0.6, 0.2, 0.2),
        (0.7, 0.15, 0.15),
        (0.5, 0.25, 0.25),
    ]

    static_profiles = [
        (200, 200),
        (450, 450),
        (750, 750),
        (900, 900),
        (300, 150),
        (600, 300),
        (900, 450),
        (900, 600),
        (150, 300),
        (300, 600),
        (450, 900),
        (600, 900),
    ]
    rng.shuffle(static_profiles)
    for idx, (ns, ew) in enumerate(static_profiles[:n_rand]):
        turn = turn_profiles[idx % len(turn_profiles)]
        write_scenario(f"train_rand_{idx:02d}", [(0, 3600, ns, ew, turn)])

    shift_profiles = [
        ((900, 300), (300, 900)),
        ((600, 150), (150, 600)),
        ((450, 900), (900, 450)),
        ((300, 600), (600, 300)),
    ]
    rng.shuffle(shift_profiles)
    for idx, ((ns_a, ew_a), (ns_b, ew_b)) in enumerate(shift_profiles[:n_shift]):
        turn_a = turn_profiles[idx % len(turn_profiles)]
        turn_b = turn_profiles[(idx + 1) % len(turn_profiles)]
        write_scenario(
            f"train_shift_{idx:02d}",
            [(0, 1800, ns_a, ew_a, turn_a), (1800, 3600, ns_b, ew_b, turn_b)],
        )


if __name__ == "__main__":
    gen_test_unseen()
    gen_train_pool()
    cfgs = sorted(f for f in os.listdir(OUT_DIR) if f.endswith(".sumocfg"))
    print(f"Generated {len(cfgs)} scenarios into {OUT_DIR}:")
    for cfg in cfgs:
        print("  -", os.path.splitext(cfg)[0])
