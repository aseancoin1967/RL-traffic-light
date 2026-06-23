"""
gen_scenarios.py — Sinh kịch bản SUMO (route + sumocfg) cho train-pool & test-unseen.

Ghi vào sumo/generated/<name>.rou.xml + <name>.sumocfg. config.py TỰ ĐỘNG đăng ký mọi
*.sumocfg trong thư mục này thành scenario (name = tên file), nên không phải sửa config.

Demand mỗi hướng tách 60/20/20 (thẳng/trái/phải); time-bin bằng nhiều <flow begin/end>.
Trục NS = north_in+south_in, trục EW = east_in+west_in.

Hai nhóm:
  • TRAIN pool  (train_rand_*, train_shift_*): để domain-randomization khi train (tùy chọn,
    dùng `trainer.py --train-pool`). Demand/ratio random TĨNH hoặc shift nhẹ.
  • TEST unseen (test_reversal, test_burst, test_peak): pattern dynamic KHÁC CHẤT, KHÔNG
    nằm trong train → dùng để đánh giá generalization.

Chạy:  python tools/gen_scenarios.py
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

# direction → (straight_route, left_route, right_route), và thuộc trục nào
DIRS = {
    "NS": ("NS_straight", "N_left", "N_right"),
    "SN": ("SN_straight", "S_left", "S_right"),  # cùng trục NS
    "EW": ("EW_straight", "E_left", "E_right"),
    "WE": ("WE_straight", "W_left", "W_right"),  # cùng trục EW
}


def _flow(fid, route, begin, end, prob):
    return (f'    <flow id="{fid}" type="vietnam_traffic" route="{route}" '
            f'begin="{begin}" end="{end}" probability="{prob:.4f}" departLane="best"/>\n')


def _bin_flows(bin_idx, begin, end, ns_per_dir, ew_per_dir):
    """Sinh flows cho 1 time-bin: ns_per_dir áp cho trục NS (NS,SN), ew_per_dir cho trục EW."""
    out = ""
    axis_demand = {"NS": ns_per_dir, "SN": ns_per_dir, "EW": ew_per_dir, "WE": ew_per_dir}
    for d, total in axis_demand.items():
        s, l, r = DIRS[d]
        ps = total * 0.6 / 3600.0
        pt = total * 0.2 / 3600.0
        out += _flow(f"f_{d}_S_{bin_idx}", s, begin, end, ps)
        out += _flow(f"f_{d}_L_{bin_idx}", l, begin, end, pt)
        out += _flow(f"f_{d}_R_{bin_idx}", r, begin, end, pt)
    return out


def write_scenario(name, bins):
    """bins: list of (begin, end, ns_per_dir, ew_per_dir)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    body = HEADER + f"\n    <!-- scenario: {name} -->\n"
    for i, (b, e, ns, ew) in enumerate(bins):
        body += _bin_flows(i, b, e, ns, ew)
    body += "\n</routes>\n"
    rou = f"{name}.rou.xml"
    with open(os.path.join(OUT_DIR, rou), "w", encoding="utf-8") as f:
        f.write(body)
    with open(os.path.join(OUT_DIR, f"{name}.sumocfg"), "w", encoding="utf-8") as f:
        f.write(SUMOCFG.format(routes=rou))


def gen_test_unseen():
    """Pattern dynamic KHÁC CHẤT so với train (static/mild) → held-out thật."""
    # NS đông nửa đầu → EW đông nửa sau (direction reversal)
    write_scenario("test_reversal", [(0, 1800, 900, 150), (1800, 3600, 150, 900)])
    # Platoon/burst: nền thấp + 2 cú bùng đột ngột
    write_scenario("test_burst", [
        (0, 600, 200, 200), (600, 900, 1000, 1000),
        (900, 1800, 200, 200), (1800, 2100, 1000, 1000),
        (2100, 3600, 200, 200),
    ])
    # Peak tăng dần rồi giảm
    write_scenario("test_peak", [(0, 1200, 200, 200), (1200, 2400, 900, 900),
                                 (2400, 3600, 200, 200)])


def gen_train_pool(n_rand=12, n_shift=4, seed=123):
    """Demand/ratio random (TĨNH) + vài shift nhẹ — dùng cho domain-randomization khi train."""
    rng = random.Random(seed)
    for i in range(n_rand):
        total = rng.choice([200, 300, 450, 600, 750, 900])
        ratio = rng.choice([0.5, 0.7, 1.0, 1.0, 1.4, 2.0])  # NS/EW (mild asym)
        ns = total
        ew = max(60, round(total / ratio))
        write_scenario(f"train_rand_{i:02d}", [(0, 3600, ns, ew)])
    for i in range(n_shift):
        a = rng.choice([300, 600, 900])
        b = rng.choice([150, 300, 600])
        write_scenario(f"train_shift_{i:02d}", [(0, 1800, a, b), (1800, 3600, b, a)])


if __name__ == "__main__":
    gen_test_unseen()
    gen_train_pool()
    files = sorted(os.listdir(OUT_DIR))
    cfgs = [f for f in files if f.endswith(".sumocfg")]
    print(f"Đã sinh {len(cfgs)} scenario vào {OUT_DIR}:")
    for c in cfgs:
        print("  -", os.path.splitext(c)[0])
