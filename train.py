import torch
import numpy as np
from game_engine import Engine
from duelling_model import MazeDuellingNetwork
from collections import deque
import time
import random
import torch.nn.functional as F
from pathlib import Path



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





if __name__ == '__main__':
    eng = Engine(model_playing=True)
    eng.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on " + device)
    policy_model = MazeDuellingNetwork().to(device)
    target_model = MazeDuellingNetwork().to(device)
    buffer = deque(maxlen=50000)
    target_model.load_state_dict(policy_model.state_dict())

    STEPS = 2000000
    opt = torch.optim.Adam(params=policy_model.parameters(), lr=0.00003)

    for step in range(STEPS):
        epsilon = max(0.05, 1.0 - step / 200000)
        start_time = time.time()
        buffer = make_replay_buffer(eng, policy_model, device, buffer, epsilon)
        loss = update_weights(policy_model, target_model, buffer, opt, device)

        if step%500 == 0:
            target_model.load_state_dict(policy_model.state_dict())

        if step%1000 == 0:
            path = Path(f"models/Duelling_{step}.pth")
            torch.save(policy_model.state_dict(), path)
            torch.save(policy_model.state_dict(), r"models/Best_player.pth")

        if step % 250 == 0:
            elapsed = time.time() - start_time
            loss_val = f"{loss:.4f}" if loss is not None else "warmup"
            print(f"iter={step} eps={epsilon:.3f} loss={loss_val} dt={elapsed:.3f}s")

