import argparse
import os
import sys
import time

import traci

from agent.dqn_agent import DQNAgent
from config import MODEL_SAVE_DIR, NUM_ACTIONS, STATE_DIM, SUMO_SCENARIO_CONFIGS, USE_DUELING
from env.traffic_env import TrafficEnv
from evaluate import FixedTimeBaseline, MaxPressureBaseline


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")


TEST_SCENARIOS = ["test_reversal", "test_burst", "test_peak"]


def default_model_path():
    candidates = [
        os.path.join(MODEL_SAVE_DIR, "w010", "dqn_final.pth"),
        os.path.join(MODEL_SAVE_DIR, "w010_pool_s1", "dqn_final.pth"),
        os.path.join(MODEL_SAVE_DIR, "w020", "dqn_final.pth"),
        os.path.join(MODEL_SAVE_DIR, "dqn_final.pth"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[-1]


def load_dqn(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    agent = DQNAgent(state_dim=STATE_DIM, num_actions=NUM_ACTIONS, use_dueling=USE_DUELING)
    agent.load(path)
    agent.epsilon = 0.0
    return agent


def build_controller(controller, env, model_path):
    if controller == "dqn":
        return load_dqn(model_path), True
    if controller == "maxpress":
        return MaxPressureBaseline(action_steps=getattr(env, "action_steps", 10)), False
    if controller == "fixed30":
        return FixedTimeBaseline(green_time=30, action_steps=getattr(env, "action_steps", 10)), False
    raise ValueError(f"Unknown controller: {controller}")


def axis_queues():
    q_ns = sum(traci.edge.getLastStepHaltingNumber(e) for e in ["north_in", "south_in"])
    q_ew = sum(traci.edge.getLastStepHaltingNumber(e) for e in ["east_in", "west_in"])
    return q_ns, q_ew


def run_demo(controller, scenario, model_path, seed=None, delay=0.01, max_steps=3600):
    if scenario not in TEST_SCENARIOS:
        raise ValueError(f"demo.py chỉ dùng test scenarios: {', '.join(TEST_SCENARIOS)}")
    if scenario not in SUMO_SCENARIO_CONFIGS:
        raise ValueError(f"Scenario '{scenario}' chưa được đăng ký trong config.py")

    env = TrafficEnv(scenario=scenario, use_gui=True, sumo_seed=seed, max_steps=max_steps)
    ctrl, is_dqn = build_controller(controller, env, model_path)
    state = env.reset(scenario=scenario, sumo_seed=seed)

    print("=" * 72)
    print(f"DEMO | controller={controller} | scenario={scenario} | seed={seed}")
    if controller == "dqn":
        print(f"model={model_path}")
    print("=" * 72)
    print("SUMO GUI is controlled by this Python script. Watch the terminal + GUI.\n")

    reward_sum = 0.0
    wait_sum = 0.0
    throughput = 0
    max_queue = 0.0
    switches = 0
    steps = 0
    done = False

    while not done:
        if is_dqn:
            action = ctrl.select_action(state, evaluate=True, action_mask=env.get_action_mask())
        else:
            action = ctrl.select_action(state, evaluate=True)

        if steps % 5 == 0:
            q_ns, q_ew = axis_queues()
            phase = "NS" if action == 0 else "EW"
            print(f"t={env.step_cnt:4d}s | qNS={q_ns:3d} qEW={q_ew:3d} | action={phase}")

        state, reward, done = env.step(action)
        info = env.last_info
        reward_sum += reward
        wait_sum += float(info.get("avg_waiting_time", 0.0))
        throughput += int(info.get("step_arrived", 0))
        max_queue = max(max_queue, float(info.get("total_queue", 0.0)))
        switches += int(bool(info.get("is_switched", False)))
        steps += 1
        time.sleep(delay)

    env.close()
    avg_wait = wait_sum / max(steps, 1)
    switch_rate = switches / max(steps, 1) * 100
    print("\nDONE")
    print(
        f"reward={reward_sum:.2f} | wait={avg_wait:.2f}s | "
        f"throughput={throughput} | max_queue={max_queue:.0f} | switch={switch_rate:.1f}%"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="SUMO GUI demo for held-out test scenarios.")
    parser.add_argument("--scenario", choices=TEST_SCENARIOS, default="test_reversal")
    parser.add_argument("--controller", choices=["dqn", "maxpress", "fixed30"], default="dqn")
    parser.add_argument("--model", default=default_model_path())
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=3600)
    parser.add_argument("--no-menu", action="store_true", help="Run directly from CLI args.")
    return parser.parse_args()


def menu(args):
    controller = args.controller
    model_path = args.model

    while True:
        print("\n" + "=" * 64)
        print("SUMO TEST DEMO")
        print(f"Controller: {controller}")
        if controller == "dqn":
            print(f"Model     : {model_path}")
        print("=" * 64)
        print("1. test_reversal - demand dao chieu NS -> EW")
        print("2. test_burst    - spike/burst bat ngo")
        print("3. test_peak     - gio cao diem tang roi giam")
        print("4. Doi controller")
        print("5. Thoat")

        choice = input("Chon (1-5): ").strip()
        scenario_map = {
            "1": "test_reversal",
            "2": "test_burst",
            "3": "test_peak",
        }

        if choice in scenario_map:
            run_demo(
                controller=controller,
                scenario=scenario_map[choice],
                model_path=model_path,
                seed=args.seed,
                delay=args.delay,
                max_steps=args.max_steps,
            )
        elif choice == "4":
            print("\n1. DQN")
            print("2. MaxPressure")
            print("3. Fixed30")
            c = input("Chon controller (1-3): ").strip()
            if c == "1":
                controller = "dqn"
            elif c == "2":
                controller = "maxpress"
            elif c == "3":
                controller = "fixed30"
            else:
                print("Lua chon khong hop le.")
        elif choice == "5":
            break
        else:
            print("Lua chon khong hop le.")


if __name__ == "__main__":
    args = parse_args()
    if args.no_menu:
        run_demo(
            controller=args.controller,
            scenario=args.scenario,
            model_path=args.model,
            seed=args.seed,
            delay=args.delay,
            max_steps=args.max_steps,
        )
    else:
        menu(args)
