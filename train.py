import torch
from game_engine import Engine
from duelling_model import MazeDuellingNetwork
from collections import deque
import time
import random



def make_replay_buffer(eng:Engine, pol_net:MazeDuellingNetwork, device, buffer:deque, epsilon:float,num_of_memories=256):
    curr_state = eng.get_state()
    for _ in range(num_of_memories):
        curr_state_tensor = torch.from_numpy(curr_state).unsqueeze(0).to(device=device, dtype=torch.float32)
        curr_mask = eng.get_mask()
        curr_mask_tensor = torch.from_numpy(curr_mask).to(device=device, dtype=torch.float32)
        if random.random() < epsilon:
            possibles = []
            for i in range(4):
                if curr_mask[i] == 0:
                    possibles.append(i)
            policy_selected_action = random.choice(possibles)
        else:
            with torch.no_grad():
                policy_output_q_values = pol_net(curr_state_tensor)
            masked_q= policy_output_q_values + curr_mask_tensor
            policy_selected_action = int(masked_q.argmax(dim=1).item())
        next_state, reward, done = eng.step(policy_selected_action)
        next_mask = eng.get_mask()
        next_mask = torch.from_numpy(next_mask).to(device=device, dtype=torch.float32)

        buffer.append({
            'curr_state' : curr_state,
            'action' : policy_selected_action,
            'reward' : reward,
            'next_state' : next_state,
            'next_mask' : next_mask,
            'done' : done
        })

        curr_state = next_state
        if done:
            eng.reset()
            curr_state = eng.get_state()

    return buffer






if __name__ == '__main__':
    eng = Engine(model_playing=True)
    eng.reset()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Training on " + device)
    model = MazeDuellingNetwork().to(device)
    buffer = deque(maxlen=50000)

    STEPS = 2000000
    opt = torch.optim.Adam(params=model.parameters(), lr=0.00003)

    for step in range(STEPS):
        epsilon = max(0.05, 1.0 - step / 200000)
        start_time = time.time()
        buffer = make_replay_buffer(eng, model, device, buffer, epsilon)
        print(buffer)
        break

