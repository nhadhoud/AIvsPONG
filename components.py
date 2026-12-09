from adafruit_display_shapes.circle import Circle
from adafruit_display_shapes.rect import Rect

SCREEN_SIZE = 240
HALF_PADDLE_WIDTH = 30
PADDLE_WIDTH = 60
PADDLE_SPEED = 2.0

class Ball:
    def __init__(self, x, y, radius, colour):
        self.radius = radius
        self.circle = Circle(x0=x, y0=y, r=radius, fill=colour, outline=colour)
        self.posx = x
        self.posy = y
        self.x_vel = 0.5
        self.y_vel = 0.5

class Paddle:
    def __init__(self, x, y, width, height, colour):
        self.width = width
        self.height = height
        self.rect = Rect(x=x, y=y, width=width, height=height, fill=colour, outline=colour)
        self.posx = x
        self.posy = y

    def draw(self, accel):
        self.posx += accel[0] * PADDLE_SPEED
        if self.posx < 0:
            self.posx = 0
        elif self.posx > SCREEN_SIZE - self.width:
            self.posx = SCREEN_SIZE - self.width
        self.rect.x = int(self.posx)

class Listener:
    def __init__(self):
        self.last = 0

    def pressed(self, button):
        if button:
            self.last = 1
            return False
        if self.last == 1:
            self.last = 0
            return True
        return False
