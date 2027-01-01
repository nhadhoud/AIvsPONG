import random
import math
import struct
from components import SCREEN_SIZE, HALF_PADDLE_WIDTH, PADDLE_SPEED

#configuration: [6,16,3] PER+Similarity b2 lr0.05 gamma0.95 buf97

#network
N_INP = 6
N_HID = 16
N_ACT = 3
N_W0 = N_INP * N_HID
N_W1 = N_HID * N_ACT
N_PARAMS = N_W0 + N_HID + N_W1 + N_ACT
GAMMA = 0.95
LR = 0.05
EPSILON_START = 0.3
EPSILON_END = 0.0
EPSILON_DECAY = 3000
NSTEP = 3
TAU = 0.05

#pre-computed constants
SCREEN_INV  = 1.0 / SCREEN_SIZE
GAMMA_CUBED = GAMMA ** NSTEP

#NVM layout: header 7B, weights 652B, steps 4B, rounds 2B = 665B
NVM_VERSION = 3
NVM_HDR_SZ = 7
NVM_STEPS_OFFSET = NVM_HDR_SZ + N_PARAMS * 4
NVM_ROUNDS_OFFSET = NVM_STEPS_OFFSET + 4
NVM_SZ = NVM_ROUNDS_OFFSET + 2

#buffer entry layout
ENTRY_SZ = 2 * N_INP + 3
IDX_ACTION = N_INP
IDX_REWARD = N_INP + 1
IDX_NEXT = N_INP + 2
IDX_DONE = 2 * N_INP + 2


class DQN:
    def __init__(self):
        lim0 = math.sqrt(2.0 / N_INP)
        lim1 = math.sqrt(2.0 / N_HID)
        self.w0 = [random.uniform(-lim0, lim0) for _ in range(N_W0)]
        self.b0 = [0.0] * N_HID
        self.w1 = [random.uniform(-lim1, lim1) for _ in range(N_W1)]
        self.b1 = [0.0] * N_ACT
        self.h = [0.0] * N_HID
        self.q = [0.0] * N_ACT
        self.h_grad = [0.0] * N_HID

    def forward(self, x):
        w0, b0, w1, b1 = self.w0, self.b0, self.w1, self.b1
        h, q = self.h, self.q
        for i in range(N_HID):
            k = i * N_INP
            s = b0[i]
            for j in range(N_INP):
                s += w0[k + j] * x[j]
            h[i] = s if s > 0.0 else 0.0
        for i in range(N_ACT):
            k = i * N_HID
            s = b1[i]
            for j in range(N_HID):
                s += w1[k + j] * h[j]
            q[i] = s
        return q

    def predict(self, x):
        self.forward(x)
        q = self.q
        best = 0
        if q[1] > q[best]: best = 1
        if q[2] > q[best]: best = 2
        return best

    def train(self, x, target_q, action):
        self.forward(x)
        h, w0, b0, w1, b1 = self.h, self.w0, self.b0, self.w1, self.b1

        td_err = target_q - self.q[action]
        if td_err > 1.0:   td_err = 1.0
        elif td_err < -1.0: td_err = -1.0

        k = action * N_HID
        h_grad = self.h_grad
        for j in range(N_HID):
            h_grad[j] = td_err * w1[k + j] if h[j] > 0.0 else 0.0

        #update output layer
        for j in range(N_HID):
            w1[k + j] += LR * td_err * h[j]
        b1[action] += LR * td_err

        #update hidden layer
        for j in range(N_HID):
            if h_grad[j] == 0.0:
                continue
            kk = j * N_INP
            for m in range(N_INP):
                w0[kk + m] += LR * h_grad[j] * x[m]
            b0[j] += LR * h_grad[j]

    def copyFrom(self, other):
        self.w0 = list(other.w0)
        self.b0 = list(other.b0)
        self.w1 = list(other.w1)
        self.b1 = list(other.b1)

    def softUpdate(self, main, tau=TAU):
        t1 = 1.0 - tau
        for lst_s, lst_m in ((self.w0, main.w0), (self.b0, main.b0), (self.w1, main.w1), (self.b1, main.b1)):
            for i in range(len(lst_s)):
                lst_s[i] = t1 * lst_s[i] + tau * lst_m[i]

    def packWeights(self, buf, off):
        for arr in (self.w0, self.b0, self.w1, self.b1):
            for v in arr:
                struct.pack_into("<f", buf, off, v)
                off += 4

    def unpackWeights(self, buf, off):
        for arr, n in ((self.w0, N_W0), (self.b0, N_HID), (self.w1, N_W1), (self.b1, N_ACT)):
            for i in range(n):
                arr[i] = struct.unpack_from("<f", buf, off)[0]
                off += 4


class ReplayBuffer:
    #PER+Similarity: slot 0 = highest priority, slot 1 = most similar state
    #buffer size of 97
    def __init__(self, size=97):
        self.buf = [[0.0] * ENTRY_SZ for _ in range(size)]
        self.prio = [1.0] * size
        self.max_prio = 1.0
        self.len = 0
        self.pos = 0
        self.size = size

    def push(self, s, a, r, ns, done):
        b = self.buf[self.pos]
        for i in range(N_INP):
            b[i] = s[i]
        b[IDX_ACTION] = float(a)
        b[IDX_REWARD] = r
        for i in range(N_INP):
            b[IDX_NEXT + i] = ns[i]
        b[IDX_DONE] = 1.0 if done else 0.0
        self.prio[self.pos] = self.max_prio
        self.pos = (self.pos + 1) % self.size
        if self.len < self.size:
            self.len += 1

    def sample(self, cur_state):
        #return (highest-priority index, most-similar-state index)
        prio_list = self.prio
        buf = self.buf
        n = self.len

        # Priority scan
        max_prio_idx = 0
        max_prio = prio_list[0]
        for i in range(1, n):
            if prio_list[i] > max_prio:
                max_prio = prio_list[i]
                max_prio_idx = i

        #similarity scan (stride 4)
        sim_idx = 0
        min_dist = 1e9
        for i in range(0, n, 4):
            dist = 0.0
            entry = buf[i]
            for k in range(N_INP):
                v = entry[k] - cur_state[k]
                dist += v * v
            if dist < min_dist:
                min_dist = dist
                sim_idx = i

        return max_prio_idx, sim_idx

    def updatePriority(self, i, p):
        self.prio[i] = p
        if p > self.max_prio:
            self.max_prio = p

    def get(self, i):
        return self.buf[i]

    def __len__(self):
        return self.len


class AIPaddle:
    def __init__(self, side="top"):
        self.main_net = DQN()
        self.target_net = DQN()
        self.target_net.copyFrom(self.main_net)
        self.replay = ReplayBuffer()
        self.side = side
        self.learning = True
        self.epsilon = EPSILON_START
        self.steps = 0
        self.rounds = 0
        self.hits = 0
        self.prev_s = None
        self.prev_a = None
        self.pend_r = 0.0
        self.pend_done = False
        # Pre-allocated n-step buffers
        self.nstep_s = [[0.0] * N_INP for _ in range(NSTEP)]
        self.nstep_a = [0] * NSTEP
        self.nstep_r = [0.0] * NSTEP
        self.nstep_ns = [[0.0] * N_INP for _ in range(NSTEP)]
        self.nstep_done = [False] * NSTEP
        self.nstep_count = 0
        self.state = [0.0] * N_INP

    #N-step return accumulator

    def nstepPush(self, s, a, r, ns, done):
        c = self.nstep_count
        sl = self.nstep_s[c]
        nl = self.nstep_ns[c]
        for i in range(N_INP):
            sl[i] = s[i]
            nl[i] = ns[i]
        self.nstep_a[c] = a
        self.nstep_r[c] = r
        self.nstep_done[c] = done
        self.nstep_count = c + 1

        if self.nstep_count >= NSTEP:
            self.nstepFlushOne()
        if done:
            self.nstepFlushAll()

    def nstepFlushOne(self):
        #compute 3-step discounted return and push to replay buffer
        r = self.nstep_r
        G = r[0] + GAMMA * r[1] + GAMMA * GAMMA * r[2]
        self.replay.push(self.nstep_s[0], self.nstep_a[0],
                         G, self.nstep_ns[2], self.nstep_done[2])
        self.shiftNstepBuffer(NSTEP)
        self.nstep_count = NSTEP - 1

    def nstepFlushAll(self):
        #flush remaining transitions with progressively shorter returns
        while self.nstep_count > 0:
            k = self.nstep_count
            G = 0.0
            gk = 1.0
            for i in range(k):
                G += gk * self.nstep_r[i]
                gk *= GAMMA
            self.replay.push(self.nstep_s[0], self.nstep_a[0], G, self.nstep_ns[k - 1], self.nstep_done[k - 1])
            self.shiftNstepBuffer(k)
            self.nstep_count -= 1

    def shiftNstepBuffer(self, count):
        for i in range(count - 1):
            sl, sr = self.nstep_s[i], self.nstep_s[i + 1]
            nl, nr = self.nstep_ns[i], self.nstep_ns[i + 1]
            for j in range(N_INP):
                sl[j] = sr[j]
                nl[j] = nr[j]
            self.nstep_a[i] = self.nstep_a[i + 1]
            self.nstep_r[i] = self.nstep_r[i + 1]
            self.nstep_done[i] = self.nstep_done[i + 1]

    def update(self, ball, paddle):
        bx = ball.posx
        by = ball.posy
        pc = paddle.posx + HALF_PADDLE_WIDTH
        off = (bx - pc) / HALF_PADDLE_WIDTH
        if off < -1.0:   off = -1.0
        elif off > 1.0:  off = 1.0

        state = self.state
        state[0] = bx * SCREEN_INV
        state[1] = by * SCREEN_INV
        state[2] = ball.x_vel
        state[3] = ball.y_vel
        state[4] = pc * SCREEN_INV
        state[5] = off

        if self.prev_s is not None and self.learning:
            r = self.pend_r
            if ball.y_vel < 0:
                r += 0.05 * (1.0 - abs(bx - pc) * SCREEN_INV)
            self.nstepPush(self.prev_s, self.prev_a, r, state, self.pend_done)
            if not self.pend_done:
                self.trainStep(state)
            self.pend_r = 0.0
            self.pend_done = False

        if self.learning and random.random() < self.epsilon:
            action = random.randint(0, 2)
        else:
            action = self.main_net.predict(state)

        if action == 0:    paddle.posx -= PADDLE_SPEED
        elif action == 2:  paddle.posx += PADDLE_SPEED
        px = paddle.posx
        if px < 0:
            paddle.posx = 0
        elif px > SCREEN_SIZE - paddle.width:
            paddle.posx = SCREEN_SIZE - paddle.width
        paddle.rect.x = int(paddle.posx)

        self.prev_s = list(state)
        self.prev_a = action

    #rewards

    def onHit(self):
        self.hits += 1
        self.pend_r += 1.0

    def endEpisode(self, reward):
        self.pend_r += reward
        self.pend_done = True
        if self.prev_s is not None and self.learning:
            self.nstepPush(self.prev_s, self.prev_a,
                            self.pend_r, self.prev_s, True)
            self.pend_r = 0.0
            self.pend_done = False
            #train for 5 steps
            for _ in range(5):
                self.trainStep(self.prev_s)
        self.prev_s = None
        self.prev_a = None
        self.pend_r = 0.0
        self.pend_done = False
        self.hits = 0
        self.nstep_count = 0

    def onMiss(self, dist=0.0):
        d = dist * SCREEN_INV * 2.0
        if d > 1.0: d = 1.0
        self.endEpisode(-3.0 - d * 2.0)

    def onOpponentMiss(self, dist=0.0):
        d = dist * SCREEN_INV * 2.0
        if d > 1.0: d = 1.0
        self.endEpisode(3.0 + d * 2.0)

    #training

    def trainStep(self, current_state):
        #dont train with a buffer with less than 40 transitions
        if len(self.replay) < 40:
            return
        self.steps += 1
        self.epsilon = max(EPSILON_END, EPSILON_START - (EPSILON_START - EPSILON_END) * self.steps / EPSILON_DECAY)

        prio_idx, sim_idx = self.replay.sample(current_state)
        self.trainOne(prio_idx)
        self.trainOne(sim_idx)

        #update target network every 5 steps
        if self.steps % 5 == 0:
            self.target_net.softUpdate(self.main_net, TAU)

    def trainOne(self, idx):
        b = self.replay.get(idx)
        s = b[0:N_INP]
        a = int(b[IDX_ACTION])
        r = b[IDX_REWARD]
        ns = b[IDX_NEXT:IDX_NEXT + N_INP]
        done = b[IDX_DONE] > 0.5

        if done:
            target = r
        else:
            mq = self.main_net.forward(ns)
            best = 0
            if mq[1] > mq[best]: best = 1
            if mq[2] > mq[best]: best = 2
            tq = self.target_net.forward(ns)
            target = r + GAMMA_CUBED * tq[best]

        self.main_net.train(s, target, a)
        td_err = abs(target - self.main_net.q[a])
        self.replay.updatePriority(idx, td_err + 0.01)

    #weight NVM storage

    def save(self):
        import microcontroller
        nvm = microcontroller.nvm
        buf = bytearray(NVM_SZ)
        buf[0] = 0xAB
        buf[1] = NVM_VERSION
        buf[2] = N_INP
        buf[3] = N_HID
        buf[4] = N_ACT
        struct.pack_into("<H", buf, 5, N_PARAMS)
        self.main_net.packWeights(buf, NVM_HDR_SZ)
        struct.pack_into("<I", buf, NVM_STEPS_OFFSET, self.steps)
        struct.pack_into("<H", buf, NVM_ROUNDS_OFFSET, self.rounds)
        for i in range(NVM_SZ):
            nvm[i] = buf[i]
        print("Saved steps:{} rounds:{} eps:{:.2f}".format(self.steps, self.rounds, self.epsilon))

    def load(self):
        import microcontroller
        nvm = microcontroller.nvm
        if nvm[0] != 0xAB:
            print("No saved state")
            return
        if nvm[2] != N_INP or nvm[3] != N_HID or nvm[4] != N_ACT:
            print("Shape mismatch")
            return
        if nvm[1] != NVM_VERSION or nvm[5] + (nvm[6] << 8) != N_PARAMS:
            print("Checkpoint format mismatch")
            return
        buf = bytearray(NVM_SZ)
        for i in range(NVM_SZ):
            buf[i] = nvm[i]
        self.main_net.unpackWeights(buf, NVM_HDR_SZ)
        self.target_net.copyFrom(self.main_net)
        self.steps = struct.unpack_from("<I", buf, NVM_STEPS_OFFSET)[0]
        self.rounds = struct.unpack_from("<H", buf, NVM_ROUNDS_OFFSET)[0]
        self.epsilon = max(EPSILON_END, EPSILON_START - (EPSILON_START - EPSILON_END) * self.steps / EPSILON_DECAY)
        print("Loaded steps:{} rounds:{} eps:{:.2f}".format(self.steps, self.rounds, self.epsilon))
