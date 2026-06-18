# DQN Agent Module

> Nguoi phu trach: Member 2

Thu muc `agent/` chua logic Reinforcement Learning cua du an dieu khien den giao thong bang SUMO. Agent duoc thiet ke doc lap voi SUMO: no chi nhan `state`, chon `action`, luu transition va cap nhat mang Q. Viec ket noi TraCI, lay du lieu tu SUMO va chen pha vang nam o `env/traffic_env.py`.

## Formulation hien tai

### State

Agent nhan vector 10 chieu:

```text
[queue_N, queue_E, queue_S, queue_W,
 wait_N,  wait_E,  wait_S,  wait_W,
 phase_NS, phase_EW]
```

- `queue_*`: tong so xe dung cho tung huong, normalize ve `[0, 1]`.
- `wait_*`: tong thoi gian cho cho tung huong, normalize ve `[0, 1]`.
- `phase_NS`, `phase_EW`: one-hot encoding cua pha xanh hien tai.

Gia tri nay phai khop voi `STATE_DIM = 10` trong `config.py`.

### Action

Agent co 2 action roi rac:

```text
0 = NS_green  # Bac-Nam xanh
1 = EW_green  # Dong-Tay xanh
```

Gia tri nay phai khop voi `NUM_ACTIONS = 2` trong `config.py`.

Agent khong truc tiep chon pha vang. Khi action moi khac pha hien tai, `TrafficEnv` tu dong chen yellow phase trong `YELLOW_DURATION` buoc SUMO truoc khi chuyen sang pha xanh moi.

### Reward

Reward duoc tinh trong `env/reward.py`:

```text
reward = -(queue / 10 + alpha * wait / 100) + bonus_queue
bonus_queue = (last_queue - current_queue) * 0.5
```

Muc tieu la giam hang doi va thoi gian cho. Phan `bonus_queue` thuong khi tong queue giam va phat khi queue tang.

## Cac file chinh

### `network.py`

Dinh nghia hai kien truc mang Q:

- `QNetwork`: DQN co ban voi cac lop fully-connected va ReLU.
- `DuelingQNetwork`: tach thanh `Value Stream` va `Advantage Stream`, sau do ket hop theo cong thuc:

```text
Q(s, a) = V(s) + A(s, a) - mean(A(s, *))
```

Du an hien tai bat `USE_DUELING = True`, nen mac dinh dung Dueling DQN.

### `memory.py`

Chua `ReplayBuffer`, luu cac transition:

```text
(state, action, reward, next_state, done)
```

Khi train, agent sample ngau nhien mot batch transition de giam tuong quan thoi gian giua cac buoc lien tiep.

### `dqn_agent.py`

Lap ghep network va replay buffer thanh agent hoan chinh:

- `select_action()`: epsilon-greedy khi training, greedy khi evaluate.
- `store()`: luu transition vao replay buffer.
- `learn()`: cap nhat Q-network bang Bellman target.
- `decay_epsilon()`: giam muc exploration sau moi episode.
- `update_target_network_if_needed()`: dong bo target network dinh ky.
- `save()` / `load()`: luu va tai model `.pth`.

## Thuat toan

Agent hien tai la Dueling DQN voi:

- Experience Replay
- Target Network
- Epsilon-Greedy Exploration
- Huber Loss (`SmoothL1Loss`)
- Adam optimizer
- Gradient clipping
- He/Kaiming initialization

## API can khop voi Environment

`TrafficEnv` can cung cap interface:

```python
state = env.reset()
next_state, reward, done = env.step(action)
env.close()
```

Trong do:

- `state` va `next_state`: `np.ndarray` co shape `(10,)`.
- `action`: `int`, chi nam trong `{0, 1}`.
- `reward`: `float`.
- `done`: `bool`, `True` khi episode ket thuc.

## Luong train tom tat

1. `TrafficEnv.reset()` khoi dong SUMO va tra ve state ban dau.
2. `DQNAgent.select_action(state)` chon pha xanh NS hoac EW.
3. `TrafficEnv.step(action)` dieu khien SUMO, chay mo phong va tra ve `next_state`, `reward`, `done`.
4. Agent luu transition vao replay buffer.
5. Agent sample batch va cap nhat Q-network.
6. Sau moi episode, trainer giam epsilon, cap nhat target network va ghi log.
