import time
import numpy as np
import pygame
import torch
from duelling_model import MazeDuellingNetwork
from game_engine import Engine


def play_best_model(
    model_path: str = "models/Duelling_154000.pth",
    episodes: int = 10,
    fps: int = 20,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MazeDuellingNetwork().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    eng = Engine(model_playing=False)

    for ep in range(episodes):
        eng.reset()
        curr_state = eng.get_state()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            curr_mask = eng.get_mask()
            state_tensor = (
                torch.from_numpy(curr_state)
                .unsqueeze(0)
                .to(device=device, dtype=torch.float32)
            )
            mask_tensor = torch.from_numpy(
                np.asarray(curr_mask, dtype=np.float32)
            ).to(device=device)

            with torch.no_grad():
                q_values = model(state_tensor)
                masked_q = q_values + mask_tensor
                action = int(masked_q.argmax(dim=1).item())

            next_state, reward, done = eng.step(action)
            total_reward += reward
            steps += 1
            curr_state = next_state

            eng.draw()
            eng.clock.tick(fps)

        print(f"episode={ep} steps={steps} reward={total_reward:.2f}")
        time.sleep(0.3)

    pygame.quit()


if __name__ == "__main__":
    play_best_model(model_path="models/Duelling_171000.pth")