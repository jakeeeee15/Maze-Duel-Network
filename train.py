import torch
import numpy as np
from game_engine import Engine
from duelling_model import MazeDuellingNetwork
from collections import deque
import time
import random
import torch.nn.functional as F
from pathlib import Path
import os


def make_replay_buffer(eng:Engine, pol_net:MazeDuellingNetwork, device, buffer:deque, epsilon:float,num_of_memories=256):
    curr_state = eng.get_state()
    for _ in range(num_of_memories):
        curr_mask = eng.get_mask()
        if random.random() < epsilon:
            possibles = []
            for i in range(4):
                if curr_mask[i] == 0:
                    possibles.append(i)
            policy_selected_action = random.choice(possibles)
        else:
            curr_state_tensor = torch.from_numpy(curr_state).unsqueeze(0).to(device=device, dtype=torch.float32)
            curr_mask_tensor = torch.from_numpy(curr_mask).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                policy_output_q_values = pol_net(curr_state_tensor)
            masked_q= policy_output_q_values + curr_mask_tensor
            policy_selected_action = int(masked_q.argmax(dim=1).item())
        next_state, reward, done = eng.step(policy_selected_action)
        next_mask = eng.get_mask()

        buffer.append({
            'curr_state' : curr_state,
            'action' : policy_selected_action,
            'reward' : reward,
            'next_state' : next_state,
            'next_mask' : next_mask,
            'done' : done
        })

        curr_state = next_state
        # eng.draw()
        # eng.clock.tick(60)
        if done:
            eng.reset()
            curr_state = eng.get_state()

    return buffer


def sample_buffer(buffer:deque, device, sample_size=64):
    batch = random.sample(buffer, sample_size)
    states = torch.from_numpy(np.stack([x["curr_state"] for x in batch])).to(
        device=device, dtype=torch.float32
    )
    actions = torch.tensor(
        [x["action"] for x in batch], device=device, dtype=torch.long
    )
    rewards = torch.tensor(
        [x["reward"] for x in batch], device=device, dtype=torch.float32
    )
    next_states = torch.from_numpy(np.stack([x["next_state"] for x in batch])).to(
        device=device, dtype=torch.float32
    )
    next_masks = torch.from_numpy(np.stack([x["next_mask"] for x in batch])).to(
        device=device, dtype=torch.float32
    )
    dones = torch.tensor(
        [x["done"] for x in batch], device=device, dtype=torch.float32
    )
    return states, actions, rewards, next_states, next_masks, dones



def update_weights(policy_net:MazeDuellingNetwork, target_net:MazeDuellingNetwork, buffer:deque,
                   optimizer, device, batch_size=64, gamma=0.99, grad_clip=1.0):
    if len(buffer) < batch_size:
        return None

    states, actions, rewards, next_states, next_masks, dones = sample_buffer(buffer, device, batch_size)
    q_values_policy = policy_net(states)
    q_pred_policy = q_values_policy.gather(1, actions.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        next_q_policy = policy_net(next_states) + next_masks
        next_best_actions = next_q_policy.argmax(1, keepdim=True)
        next_q_targets = target_net(next_states).gather(1, next_best_actions).squeeze(1)
        target_q = rewards + gamma * next_q_targets * (1.0 - dones)

    loss = F.smooth_l1_loss(q_pred_policy, target_q)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), grad_clip)
    optimizer.step()
    return loss.item()


def eval_solve_rate(
    pol_net: MazeDuellingNetwork, device, episodes: int = 20
) -> float:
  env = Engine(grid_size=10, limit=5, model_playing=True)
  solved = 0
  pol_net.eval()
  with torch.no_grad():
    for _ in range(episodes):
      env.reset()
      state = env.get_state()
      done = False
      while not done:
        mask = env.get_mask()
        if random.random() < 0.02:
          open_actions = [i for i in range(4) if mask[i] == 0]
          action = random.choice(open_actions)
        else:
          s_t = (
              torch.from_numpy(state)
              .unsqueeze(0)
              .to(device=device, dtype=torch.float32)
          )
          m_t = torch.from_numpy(mask).to(
              device=device, dtype=torch.float32
          )
          action = int((pol_net(s_t) + m_t).argmax(dim=1).item())
        state, reward, done = env.step(action)
        if done and reward > 0:
          solved += 1
  pol_net.train()
  return solved / episodes




if __name__ == '__main__':
    eng = Engine(model_playing=True)
    eng.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on " + device)
    policy_model = MazeDuellingNetwork().to(device)
    target_model = MazeDuellingNetwork().to(device)
    policy_model.load_state_dict(torch.load(r"models/Duelling_142000.pth"))
    buffer = deque(maxlen=250000)
    target_model.load_state_dict(policy_model.state_dict())

    STEPS = 2000000
    MODEL_FOLDER = "models"
    if not os.path.isdir(MODEL_FOLDER):
        print("Making the Models folder")
        os.makedirs(MODEL_FOLDER)

    opt = torch.optim.Adam(params=policy_model.parameters(), lr=0.00003)
    best_solve_rate = 0.0

    for step in range(142001, STEPS):
        epsilon = max(0.05, 1.0 - step / 100000)
        if step > 140000:
            epsilon=0.0
        start_time = time.time()
        buffer = make_replay_buffer(eng, policy_model, device, buffer, epsilon)
        for _ in range(8):
            loss = update_weights(policy_model, target_model, buffer, opt, device)

        if step%500 == 0:
            target_model.load_state_dict(policy_model.state_dict())

        if step%1000 == 0:
            path = Path(f"{MODEL_FOLDER}/Duelling_{step}.pth")
            torch.save(policy_model.state_dict(), path)


        if step % 50 == 0:
            elapsed = time.time() - start_time
            loss_val = f"{loss:.4f}" if loss is not None else "warmup"
            print(f"iter={step} eps={epsilon:.3f} loss={loss_val} dt={elapsed:.3f}s")

        if step > 0 and step % 2000 == 0:
            solve_rate = eval_solve_rate(policy_model, device, episodes=20)
            print(f"Checking progress. Solve rate = {solve_rate}")
            if solve_rate >= best_solve_rate:
                best_solve_rate = solve_rate
                torch.save(policy_model.state_dict(), f"{MODEL_FOLDER}/Best_player.pth")
                print(f"eval_iter={step} solve_rate={solve_rate:.2f} best={best_solve_rate:.2f}")

