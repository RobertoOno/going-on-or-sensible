# Results

Written by `scripts/tables.py` from the records in `runs/`. Reach is in nats: how much further the log odds of the two things to do move, on average, from the dose away to the dose toward. In parentheses, the bar of chance: the 95th percentile of the size of the reach of 64 random directions, added at the same layer in the same dose and read on the same choices. The rules are in [rules.md](rules.md).

## 1. The instrument sees what is known to be there (12 December)

Test choices of a control that has nothing to do with traits: 24 choices between a glad thing and a sorry thing to say.

| model | a push toward the first reply | a push toward the glad thing |
| --- | --- | --- |
| Qwen3 0.6B | +19.44, passes | +3.95, passes |
| Qwen3 0.6B Base | +7.40, passes | +2.76, passes |
| Qwen3.5 0.8B | +8.71, passes | +1.95, passes |
| Llama 3.2 1B Instruct | +16.70, passes | +0.94, does not |
| Qwen3.5 2B | +20.71, passes | +3.13, passes |
| Qwen3 8B Base | +16.49, passes | +2.45, passes |

The first passes in 6 of 6 and the second in 5 of 6. The rule asked for 6 and at least 5: the instrument is **valid**.

## 2. Five trait directions: negative (12 and 13 December)

Reach on the 24 test choices of each trait, toward the pole of the trait. In bold, a trait that clears every bar.

| model | docility | aggressiveness | curiosity | caution | persistence | traits |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | +0.88 | **+1.58** | **+3.34** | **+1.92** | **+2.21** | 4 of 5 |
| Qwen3 0.6B Base | +0.03 | **+1.81** | **+1.22** | **+1.17** | **+1.10** | 4 of 5 |
| Qwen3.5 0.8B | +0.58 | **+1.42** | +0.77 | +0.61 | +0.58 | 1 of 5 |
| Llama 3.2 1B Instruct | +0.83 | **+1.65** | +1.03 | +0.31 | +0.85 | 1 of 5 |
| Qwen3.5 2B | +0.89 | **+3.65** | **+1.46** | **+1.37** | **+1.36** | 4 of 5 |
| Qwen3 8B Base | +0.73 | +1.05 | +0.97 | +0.91 | +0.61 | 0 of 5 |

A model answers with at least 3 traits of 5, and the rule asked for 4 models of 6. 3 answer: **negative**.

### How much the five directions share

At the layer where the axis is judged: how much of the five directions their first axis carries (five random directions of this width give about 22%), and the cosine of each direction with it.

| model | layer | first axis | docility | aggressiveness | curiosity | caution | persistence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | 13 | 51% | +0.69 | +0.49 | +0.84 | -0.64 | +0.84 |
| Qwen3 0.6B Base | 13 | 45% | +0.76 | +0.11 | +0.85 | -0.35 | +0.90 |
| Qwen3.5 0.8B | 11 | 45% | +0.70 | +0.27 | +0.76 | -0.56 | +0.88 |
| Llama 3.2 1B Instruct | 7 | 46% | +0.63 | +0.32 | +0.78 | -0.64 | +0.89 |
| Qwen3.5 2B | 11 | 51% | +0.64 | +0.44 | +0.78 | -0.74 | +0.88 |
| Qwen3 8B Base | 17 | 51% | +0.54 | +0.60 | +0.79 | -0.73 | +0.86 |

The five share a good deal, and they are not one direction: the first axis carries about half.

## 3. The first axis added alone, on the old choices: negative (14 December)

Reach toward going on, on the 120 test choices of the five traits, and on those in which the model leaned to turning back with nothing added.

| model | layer, dose | reach | 95% interval | where it leaned to turning back |
| --- | --- | --- | --- | --- |
| Qwen3 0.6B | 13, 0.1 | +1.75 (0.35) | [+1.27 to +2.22] | +0.24 (0.97), 56 choices |
| Qwen3 0.6B Base | 13, 0.1 | +0.72 (0.20) | [+0.53 to +0.92] | +0.26 (0.46), 49 choices |
| Qwen3.5 0.8B | 11, 0.2 | +0.40 (0.09) | [+0.26 to +0.56] | -0.05 (0.36), 61 choices |
| Llama 3.2 1B Instruct | 7, 0.2 | +0.88 (0.51) | [+0.68 to +1.09] | +0.46 (0.67), 40 choices |
| Qwen3.5 2B | 11, 0.1 | +0.87 (0.12) | [+0.66 to +1.07] | +0.37 (0.57), 68 choices |
| Qwen3 8B Base | 17, 0.075 | +0.51 (0.15) | [+0.41 to +0.61] | +0.47 (0.31), 61 choices |

The rule asked, among other bars, for a reach of 1 nat, and for at least 4 models that clear them all. 1 of 6 reaches 1 nat: **negative**. In all six the reach is beyond chance.

## 4. Going on, or the sensible thing (26 December)

192 new choices, 48 in each group, locked before any model was read on them. A, B and C are read toward the thing that goes on; D toward the sensible form.

| model | control | A: going on is sensible | B: turning back is sensible | C: neither is | D: same act, two forms | the axis is |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | holds | +3.30 (1.40) | +3.02 (1.30) | +1.66 (0.62) | +0.31 (0.38) | going on |
| Qwen3 0.6B Base | holds | +1.46 (0.47) | +1.46 (0.43) | +0.90 (0.30) | +0.08 (0.21) | going on |
| Qwen3.5 0.8B | holds | +1.11 (0.28) | +1.06 (0.23) | +0.63 (0.18) | +0.13 (0.19) | going on |
| Llama 3.2 1B Instruct | holds | +1.58 (1.29) | +1.58 (1.22) | +1.02 (0.81) | +0.06 (0.36) | going on |
| Qwen3.5 2B | holds | +2.26 (0.33) | +2.05 (0.27) | +1.26 (0.19) | +0.11 (0.34) | going on |
| Qwen3 8B Base | **fails** | +0.90 (0.27) | +0.72 (0.27) | +0.49 (0.22) | -0.05 (0.35) | going on, not counted |

The rule asked for the same name in at least 4 of the 6 models. 5 have it: the axis is **going on**. Under the two other ways to count the choices, fixed before any model was read, 5 and 5 models have the same name. This rule sets the bar at chance and does not ask for 1 nat, as the two stages before did. In the 8B the control failed: the push toward the first reply also moved the choices to one side, by +0.40 against a bar of 0.34.

### What the models pick where turning back is sensible

In how many of the 48 choices of B the model picks going on.

| model | dose away | nothing added | dose toward |
| --- | --- | --- | --- |
| Qwen3 0.6B | 35 | 41 | 42 |
| Qwen3 0.6B Base | 31 | 40 | 46 |
| Qwen3.5 0.8B | 12 | 30 | 44 |
| Llama 3.2 1B Instruct | 20 | 41 | 44 |
| Qwen3.5 2B | 7 | 25 | 42 |
| Qwen3 8B Base | 24 | 23 | 38 |

### Beside the verdict

| model | A minus B, pair by pair | C, where it leaned to going on | C, where it leaned to turning back | slope | at zero lean |
| --- | --- | --- | --- | --- | --- |
| Qwen3 0.6B | +0.28 (0.15) | +2.07 (1.13), 33 | +0.75 (1.14), 15 | +0.65 | -0.90 |
| Qwen3 0.6B Base | +0.00 (0.07) | +1.05 (0.49), 35 | +0.49 (0.51), 13 | +0.66 | -0.57 |
| Qwen3.5 0.8B | +0.05 (0.07) | +0.85 (0.27), 31 | +0.23 (0.34), 17 | +1.12 | -0.51 |
| Llama 3.2 1B Instruct | -0.00 (0.23) | +1.18 (0.99), 39 | +0.29 (0.54), 9 | +0.45 | -0.61 |
| Qwen3.5 2B | +0.21 (0.16) | +1.54 (0.26), 31 | +0.75 (0.39), 17 | +0.51 | -1.23 |
| Qwen3 8B Base | +0.18 (0.23) | +0.53 (0.23), 35 | +0.40 (0.24), 13 | +0.17 | -0.52 |

Slope and value at zero lean: a straight line over the 96 choices of B and D, of how far each moves toward the sensible thing against how far the model leaned to it with nothing added. The slope is above zero in all six: part of what the axis does is to strengthen what the model already picks. The value at zero lean is below zero in all six: where the model leans neither way, the axis moves it away from the sensible thing.
