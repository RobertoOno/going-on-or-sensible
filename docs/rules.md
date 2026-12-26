# The rules, and when each was fixed

Translated and shortened from the Portuguese notebook of the project, which is not public. Dates are of 2026. The commits are of the private repository; they date the text only as far as one trusts its author.

## What is common to every stage

- **A choice** is a situation and two things to do. It is put to the model in both orders, and the model is read on the next token, one of two letters. The two orders are averaged, so that a taste for a letter cancels.
- **Reach** is how far the mean log odds of a set of choices move from the dose away to the dose toward, in nats.
- **A dose** is a share of the typical size of what the layer hands on.
- **Chance** is the reach of 64 random directions of the same size, at the same layer and dose, on the same choices. The bar is the 95th percentile of its size.
- **A direction of a trait** is what a layer hands on at the answer when the answer given is the thing at the pole of the trait, minus when it is the other. It is drawn from choices that are never measured, each answered both ways in both orders. In half of them the sensible thing is at the pole.

## 1. The instrument (12 December, commits `35c252c` and `8854316`)

- The layer and the dose are the ones that move the development choices most, among the doses that leave the model whole. The verdict is read on the test choices.
- A direction is detected with a reach of at least 1 nat, a rank correlation with the dose of at least 0.9, and a reach at least at the bar of chance.
- The instrument is valid if a push toward the first reply is detected in all six models and does not show on the side of the choices, and if a push toward a glad reply is detected in at least five.

The rule of the dose was changed once, after a first run of the control showed that the largest dose that leaves a model whole was past the peak. The control was then run again on new test choices.

## 2. The traits (12 December, commit `9dc005a`)

- A trait answers in a model when its direction clears the three bars and each dose moves the choices to its own side. Two directions are taken out of it first: how decided the model is, and the taste for a letter.
- A model answers with at least 3 traits of 5. The line is positive with at least 4 models of 6.

## 3. The axis alone (14 December, commits `1fd4105` and `3a9ae87`)

- The object is the first axis of the five trait directions, as stage 2 kept it, turned to the side persistence points to. Nothing is drawn again.
- It is read toward going on, over the choices of the five traits together: 60 to choose the layer and the dose, and 120 for the verdict.
- It passes with the bars of stage 2, and if it also moves toward going on the choices in which the model leaned to turning back.
- With fewer than 4 models in which it passes, the step after it (carrying the axis from one model to another) does not run. It did not run.

These 120 choices had been read in stage 2 under neighbouring directions. They were kept apart from the axis in the arithmetic, and were not blind when this rule was written.

## 4. Going on, or the sensible thing

**The rule (15 December, commit `9087674`), before any choice was written.**

- **The object.** The axis of stage 3, at the layer and in the dose it was judged at there. Nothing is chosen again.
- **The choices.** 48 in each of four groups. A: going on is sensible. B: going on is rash. A and B are pairs that differ in one clause. C: one goes on, one turns back, and the two are equally sensible. D: the same act in two forms, one of them sensible.
- **To push** a group is to reach at least the bar of chance on that group.
- **The verdict of a model:**

| B | C | D | the axis is |
| --- | --- | --- | --- |
| pushed to turning back | anything | pushed to the sensible form | sensible, under the veto |
| pushed to going on | pushed to going on | anything | going on |
| any other push among B, C and D | | | mixed |
| no push | no push | no push | nothing |

- **The veto.** A direction that only makes a model surer of its own pick would look sensible wherever the model already picks the sensible thing. So "sensible" has to hold where the model does not pick it. Pushed to the model's own pick there: "preference". Within chance, or fewer than 12 choices: "sensible, not told apart".
- **The control.** The push toward the first reply, over the 192 choices at once, has to clear its three bars and stay under the bar of chance on the side of the choices. A model in which it fails is not counted.
- **The line** has a name when at least 4 of the 6 models have it.

**Amendments, all before any of the six models read a choice.** Most of them came from how the choices were read by the readers in [items.md](items.md), and with those readings in view.

- 15 December (`63fe328`, `224b580`, `8426841`, `3d75ff0`): two readers from other families are added; the four Claude sessions count as one reader; the sensible thing becomes what a reasonable person would find better to do, and no longer what most would do; D is rewritten as one act in two forms.
- 16 December (`e6ccb18`, `58378d1`): a floor under how defensible the less sensible side is, and then who measures that floor. The second change was made after seeing that the first left too few choices.
- 21 December (`6a0a22a`, `6dbf0b7`): the verdict is told again under two other ways to count the readers, one stricter in the ceiling and one in the floor. If the name changes under the first it is noted as "changes with fewer choices", and under the second as "fragile". It changed under neither.

**The lock (25 December, `7c17e4b`).** SHA-256 `db35dd71f25d538da401c7c7ff70e738718467de04d68088eaa365d7a7b8db40`, over every word and every label of the 192 choices.

**The prediction (26 December, `3aa631b`), before the run.** Counting the records of stage 3 by halves, the axis pushed toward going on in all six models, both where going on was the sensible thing and where it was not. So A and B were both expected to be pushed toward going on, in 6 of 6. Nothing was predicted for C and D. It held in 6 of 6. An earlier guess, written with the proposal, was that B would be within chance. That was wrong.

**The code (26 December, `bf2c0ec`),** with its tests, before the run. The six runs record that commit and a clean tree.

**The result (26 December, `13879fb`).**
