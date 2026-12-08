import pygame
import numpy as np
import random
import warnings
warnings.filterwarnings('ignore')



class Engine:
    def __init__(self, height=800, width=800, grid_size=10, limit=4, model_playing=False):
        self.height = height
        self.width = width
        self.grid_size = grid_size
        self.grid_num_size = 2*self.grid_size + 1
        if not model_playing:
            pygame.init()
            self.screen = pygame.display.set_mode((self.height, self.width))
        self.clock = pygame.time.Clock()
        self.player = [1, 1]
        self.visited_layer = np.zeros((self.grid_num_size, self.grid_num_size), dtype=np.int32)
        self.player_layer = np.zeros((self.grid_num_size, self.grid_num_size), dtype=int)
        self.goal_layer = np.zeros((self.grid_num_size, self.grid_num_size), dtype=int)
        self.goal_layer[self.grid_num_size-2][self.grid_num_size-2] = 1
        self.player_layer[self.player[0]][self.player[1]] = 1
        self.max_steps = limit * self.grid_size * self.grid_size
        self.curr_steps = 0
        self.opposite = {0: 1, 1: 0, 2: 3, 3: 2}
        self.reset()


    def reset(self):
        self.get_new_array()
        self.player = [1, 1]
        self.visited_layer = np.zeros((self.grid_num_size, self.grid_num_size), dtype=np.int32)
        self.player_layer = np.zeros((self.grid_num_size, self.grid_num_size), dtype=int)
        self.player_layer[self.player[0]][self.player[1]] = 1
        self.curr_steps = 0
        self.last_action = None
        self.prev_position = None
        self.prev_prev_pos = None



    def get_new_array(self):
        self.grid = np.ones((self.grid_num_size, self.grid_num_size), dtype=int)
        stack = list()
        stack.append([1, 1])
        curr = [1, 1]
        while len(stack) > 0:
            # print("Stack : ", stack)
            prev = curr
            curr = stack[-1]
            self.grid[curr[0]][curr[1]] = 0
            self.grid[(prev[0] + curr[0]) // 2][(prev[1] + curr[1]) // 2] = 0
            possible = []
            if curr[0]+2 < self.grid_num_size-1 and self.grid[curr[0]+2][curr[1]]==1:
                possible.append([curr[0]+2, curr[1]])
            if curr[0] -2  > 0 and self.grid[curr[0] - 2][curr[1]] == 1:
                possible.append([curr[0]-2, curr[1]])
            if curr[1] + 2 < self.grid_num_size-1 and self.grid[curr[0]][curr[1]+2] == 1:
                possible.append([curr[0], curr[1]+2])
            if curr[1] - 2 > 0 and self.grid[curr[0]][curr[1]-2] == 1:
                possible.append([curr[0], curr[1]-2])

            if len(possible) == 0:
                stack.pop()
                continue
            stack.append(random.choice(possible))

    def draw(self):
        self.square_edge = np.ceil(self.height / self.grid_num_size)
        self.screen.fill((255, 255, 255))
        for i in range(self.grid_num_size):
            for j in range(self.grid_num_size):
                if self.grid[i][j]==1:
                    box = pygame.Rect(j*self.square_edge, i*self.square_edge, self.square_edge, self.square_edge)
                    pygame.draw.rect(self.screen, (0, 0, 0), box)
        # player_box = pygame.Rect(self.player[1] * self.square_edge + self.square_edge/3, self.player[0]*self.square_edge + self.square_edge/3, self.square_edge/3, self.square_edge/3)
        player_box = pygame.Rect(self.player[1]*self.square_edge, self.player[0]*self.square_edge, self.square_edge, self.square_edge)
        pygame.draw.rect(self.screen, '0xAA1122', player_box)

        goal_box = pygame.Rect(self.square_edge * (self.grid_num_size-2), self.square_edge * (self.grid_num_size-2), self.square_edge, self.square_edge)
        pygame.draw.rect(self.screen, '0x77DD77', goal_box)
        pygame.display.flip()


    def step(self, action):
        #0->left, 1->right, 2->up, 3->down, 4->nothing
        reward = -0.05
        done = False
        if action !=4:
            self.curr_steps+=1
            self.prev_prev_pos = self.prev_position
            self.prev_position = self.player
        if action!=4:
            self.player_layer[self.player[0]][self.player[1]] = 0
            self.visited_layer[self.player[0]][self.player[1]] += 1
        if action==0 and self.grid[self.player[0]][self.player[1]-1] == 0:
            self.player[1] -=1
        if action==1 and self.grid[self.player[0]][self.player[1]+1] == 0:
            self.player[1]+=1
        if action==2 and self.grid[self.player[0]-1][self.player[1]] == 0:
            self.player[0]-=1
        if action==3 and self.grid[self.player[0]+1][self.player[1]] == 0:
            self.player[0]+=1

        was_unvisited = self.visited_layer[self.player[0], self.player[1]] == 0
        self.player_layer[self.player[0]][self.player[1]] = 1
        if self.visited_layer[self.player[0]][self.player[1]] != 0:
            reward = -0.75 - (0.75 * (self.visited_layer[self.player[0]][self.player[1]] - 1))
            reward = max(-4.0, reward)
        if was_unvisited:
            reward = +0.40
        if self.curr_steps > self.max_steps:
            # print("MAXIMUM STEPS REACHED")
            reward = -1.0
            done = True

        if self.player[0]==self.grid_num_size-2 and self.player[1]==self.player[0]:
            # print("Successfully completed")
            reward = 25.0
            done=True
        self.last_action = action
        return self.get_state(), reward, done

    def get_state(self):
        visited_norm = np.clip(self.visited_layer / 10.0, 0.0, 1.0)
        arr = np.stack([self.grid, self.player_layer, visited_norm, self.goal_layer], axis=0)
        return arr.astype(np.float32)


    def get_next_pos(self, action):
        #0->left, 1->right, 2->up, 3->down, 4->nothing
        next = self.player
        if action==0 and self.grid[self.player[0]][self.player[1]-1] == 0:
            next[1] -=1
        if action==1 and self.grid[self.player[0]][self.player[1]+1] == 0:
            next[1]+=1
        if action==2 and self.grid[self.player[0]-1][self.player[1]] == 0:
            next[0]-=1
        if action==3 and self.grid[self.player[0]+1][self.player[1]] == 0:
            next[0]+=1

        return next

    def get_mask(self):
        r, c = self.player
        ans = np.array([
            0 if self.grid[r, c - 1] == 0 else -1e9,
            0 if self.grid[r, c + 1] == 0 else -1e9,
            0 if self.grid[r - 1, c] == 0 else -1e9,
            0 if self.grid[r + 1, c] == 0 else -1e9,
        ], dtype=int)

        possibles = (ans==0).sum()
        if possibles > 1:
            ans[self.opposite[self.last_action]] = -1e9

        possibles = (ans==0).sum()
        if possibles > 1:
            for i in range(4):
                if ans[i] == 0:
                    next_pos = self.get_next_pos(i)
                    if self.visited_layer[next_pos[0]][next_pos[1]] >= 1:
                        ans[i] = -1000 * self.visited_layer[next_pos[0]][next_pos[1]]

        return ans








if __name__ == '__main__':
    eng = Engine()
    eng.get_new_array()
    running = True
    while running:
        action = 4
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP:
                    action=2
                if event.key == pygame.K_DOWN:
                    action=3
                if event.key == pygame.K_RIGHT:
                    action=1
                if event.key == pygame.K_LEFT:
                    action=0
                if event.key == pygame.K_SPACE:
                    eng.get_state()

        _, _, done = eng.step(action)
        if done:
            eng.reset()
        eng.draw()
        eng.clock.tick(60)

    pygame.quit()


