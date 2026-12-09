import displayio
import time
import random
import board
import gc
from adafruit_clue import clue
from components import Ball, Paddle, Listener, SCREEN_SIZE, HALF_PADDLE_WIDTH, PADDLE_SPEED, PADDLE_WIDTH
from ai_paddle import AIPaddle

RADIUS = 5
BALL_SPEED_INC = 0.04
BALL_SPEED_MAX = 2.0
FRAME_TIME = 1/60

aBtn=Listener()
bBtn=Listener()

gc.collect()
print("Free RAM:", gc.mem_free(), "bytes")

ai=AIPaddle(side="top")
time.sleep(1)
ai.load()

gc.collect()
print("Free RAM after init:", gc.mem_free(), "bytes")

bspeed = 1.0

def mk(centred=False):
    global bspeed
    bspeed = 1.0
    if centred:
        sx = RADIUS + random.random() * (SCREEN_SIZE - 2 * RADIUS)
        ball = Ball(int(sx), 60, RADIUS, colour=0xFF0000)
        ball.posx = sx
        ball.x_vel = 0.5 if random.random() > 0.5 else -0.5
        ball.y_vel = 0.5
    else:
        ball = Ball(SCREEN_SIZE//2, 60, RADIUS, colour=0xFF0000)
    paddle1 = Paddle(90,228,PADDLE_WIDTH,2,colour=0xFFFFFF)
    paddle2 = Paddle(90,12,PADDLE_WIDTH,2,colour=0xFFFFFF)
    group = displayio.Group()
    group.append(ball.circle)
    group.append(paddle1.rect)
    group.append(paddle2.rect)
    board.DISPLAY.root_group=group
    return ball,paddle1,paddle2

def stepBall(ball,paddle1,paddle2):
    global bspeed
    ball.posx += ball.x_vel * RADIUS * bspeed
    ball.posy += ball.y_vel * RADIUS *bspeed
    if ball.posx < RADIUS:
        ball.posx = RADIUS
        ball.x_vel =- ball.x_vel
    if ball.posx > SCREEN_SIZE-RADIUS:
        ball.posx = SCREEN_SIZE-RADIUS
        ball.x_vel =- ball.x_vel
    if ball.posy < RADIUS: return "WIN"
    if ball.posy > SCREEN_SIZE-RADIUS: return "LOSE"
    if (ball.y_vel > 0 and ball.posy + RADIUS >= 228 and ball.posy + RADIUS <= 233 and paddle1.posx <= ball.posx <= paddle1.posx + PADDLE_WIDTH):
        ball.y_vel =- ball.y_vel
        ball.posy = 228-RADIUS
        o = (ball.posx - (paddle1.posx + HALF_PADDLE_WIDTH)) / HALF_PADDLE_WIDTH
        if o <- 1: o =- 1.0
        elif o > 1: o = 1.0
        ball.x_vel = o * 0.8
        if bspeed < BALL_SPEED_MAX: bspeed += BALL_SPEED_INC
        ball.circle.x0=int(ball.posx)
        ball.circle.y0=int(ball.posy)
        return "HB"
    if (ball.y_vel < 0 and ball.posy - RADIUS <= 14 and ball.posy - RADIUS >= 7 and paddle2.posx <= ball.posx <= paddle2.posx + PADDLE_WIDTH):
        ball.y_vel =- ball.y_vel
        ball.posy = 14 + RADIUS
        o = (ball.posx - (paddle2.posx + HALF_PADDLE_WIDTH)) / HALF_PADDLE_WIDTH
        if o <- 1:o =- 1.0
        elif o > 1: o = 1.0
        ball.x_vel = o * 0.8
        if bspeed < BALL_SPEED_MAX: bspeed += BALL_SPEED_INC
        ball.circle.x0 = int(ball.posx)
        ball.circle.y0 = int(ball.posy)
        return "HT"
    ball.circle.x0 = int(ball.posx)
    ball.circle.y0 = int(ball.posy)
    return None

def missDistance(ball, paddle):
    pc = paddle.posx + HALF_PADDLE_WIDTH
    return abs(ball.posx - pc)

def trackPaddle(ball,paddle):
    diff=ball.posx - (paddle.posx + HALF_PADDLE_WIDTH)
    if diff > 1:paddle.posx += PADDLE_SPEED
    elif diff < -1:paddle.posx -= PADDLE_SPEED
    if paddle.posx < 0: paddle.posx = 0
    elif paddle.posx > SCREEN_SIZE - paddle.width: paddle.posx = SCREEN_SIZE - paddle.width
    paddle.rect.x = int(paddle.posx)

def trainMode():
    ball,paddle1,paddle2 = mk(centred=True)
    hits = 0
    best = 0
    ai.learning = True
    print("TRAIN vs TRACKER B=play")
    print("eps:{:.2f} buf:{} steps:{}".format(ai.epsilon,len(ai.replay),ai.steps))
    while True:
        if bBtn.pressed(clue.button_b):
            ai.save()
            print("Saved weights; rounds:{} best:{} eps:{:.2f} steps:{}".format(ai.rounds,best,ai.epsilon,ai.steps))
            return

        trackPaddle(ball,paddle1)
        ai.update(ball,paddle2)
        r = stepBall(ball,paddle1,paddle2)

        if r == "HT":
            ai.onHit()
            hits += 1
        elif r == "WIN":
            d = missDistance(ball,paddle2)
            ai.onMiss(dist=d)
            if hits > best: best=hits
            ai.rounds += 1
            gc.collect()
            print("rounds:{} MISS hits:{} best:{} e:{:.2f} buf:{} ram:{}".format(ai.rounds,hits,best,ai.epsilon,len(ai.replay),gc.mem_free()))
            hits = 0
            ball,paddle1,paddle2 = mk(centred=True)
        elif r == "LOSE":
            d = missDistance(ball,paddle1)
            ai.onOpponentMiss(dist=d)
            if hits > best:best=hits
            ai.rounds += 1
            gc.collect()
            print("rounds:{} SCORE hits:{} best:{} e:{:.2f} buf:{} ram:{}".format(ai.rounds,hits,best,ai.epsilon,len(ai.replay),gc.mem_free()))
            hits = 0
            ball,paddle1,paddle2 = mk(centred=True)

def playMode():
    ball,paddle1,paddle2 = mk()
    playerScore = 0
    aiScore = 0
    hits = 0
    best = 0
    ai.learning = False
    print("PLAY A=train")
    while True:
        start = time.monotonic()
        if aBtn.pressed(clue.button_a): return

        paddle1.draw(clue.acceleration)
        ai.update(ball,paddle2)

        r = stepBall(ball,paddle1,paddle2)

        if r == "HB" or r == "HT":
            hits += 1
        elif r == "WIN":
            playerScore += 1
            if hits > best: best=hits
            hits = 0
            print("YOU {}-{}".format(playerScore,aiScore))
            time.sleep(1)
            ball,paddle1,paddle2 = mk()
        elif r == "LOSE":
            aiScore += 1
            if hits > best: best=hits
            hits = 0
            print("AI {}-{}".format(playerScore,aiScore))
            time.sleep(1)
            ball,paddle1,paddle2 = mk()
        
        elapsed = time.monotonic() - start
        remaining = FRAME_TIME - elapsed
        if remaining > 0:
            time.sleep(remaining)

print("A=TRAIN(vs tracker) B=PLAY")
mode=None
while True:
    if mode is None:
        if aBtn.pressed(clue.button_a): mode = "TRAIN"
        if bBtn.pressed(clue.button_b): mode = "PLAY"
    elif mode == "TRAIN":
        trainMode()
        mode = "PLAY"
    elif mode == "PLAY":
        playMode()
        mode = "TRAIN"
