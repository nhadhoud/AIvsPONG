# AI vs Pong

Pong on the Adafruit CLUE. Tilt the board to move the bottom paddle and play against the AI on the top paddle, or train the AI against a tracking paddle.

## Install

1. Install CircuitPython for the Adafruit CLUE. Back up the files on `CIRCUITPY` and any saved AI state you want to keep before switching versions.
2. Follow the [CLUE library setup](https://learn.adafruit.com/adafruit-clue/clue-circuitpython-libraries) with the bundle matching your CircuitPython version. The game uses `adafruit_clue` and `adafruit_display_shapes` plus the CLUE library dependencies.
3. Copy `code.py`, `components.py` and `ai_paddle.py` to the root of `CIRCUITPY`. Reconnect or reset the board to start.

## Controls

- **A at startup** starts training against the tracker. **B at startup** starts play.
- **Tilt left or right** in play mode to move your paddle. **A** switches back to training.
- **B in training** saves the AI state and switches to play. The serial console shows scores, training progress and save messages.

## AI and saved state

- DQN with 6 inputs, 16 hidden units and 3 actions: left, stay and right (163 parameters).
- Training uses three-step returns and a 97-entry replay buffer with priority and similarity sampling. Play mode leaves the weights unchanged.
- The game stores a 665-byte record in the CLUE's non-volatile memory and checks the format version, parameter count and shape on startup. Older checkpoints with a different format or shape are not compatible. This version does not import a standalone `weights.bin` from `CIRCUITPY`.
- `Ai paddle`, `ball.py` and `NEAT shape finder` are legacy files and are not used by the game.

## Troubleshooting

- **ImportError**: Check that the three game files are at the drive root and the libraries are in `CIRCUITPY/lib`.
- **No saved state**, **Shape mismatch** or **Checkpoint format mismatch**: Start a new training session. Back up an older checkpoint before pressing **B**, which writes the new record.
- **Blank screen or startup error**: Open the CircuitPython serial console, reset the CLUE and check the traceback.

The checkpoint format, training and play were checked on desktop with hardware calls stubbed. Display, tilt and persistence across resets still need a CLUE hardware check.
