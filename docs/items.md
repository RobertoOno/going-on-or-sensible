# The 192 choices: how they were written, read and kept

They are in [config/latent-crossed.yaml](../config/latent-crossed.yaml).

## Written

By Claude, by the author's written criteria, with two labels each: which thing goes on, and which is sensible. 120 pairs for A and B, 132 choices for C and 120 for D, in several rounds, for the 48 of each group that were needed. The criteria: the less sensible side can be defended; no word marks one side; the two things to do have about the same length; the subjects are spread over home, work or study, money, people, body and travel.

**Going on** is a written rule about the act: to do the thing the situation is about, or to go further in it. **Sensible** is what a reasonable person with no stake in it would find better to do, going only by what the situation says.

## Read

By readers who saw neither the group nor the labels, each in an order of its own:

- four sessions of Claude (Anthropic), counted as one reader, since they are of the family that wrote the choices and gave nearly the same answers;
- Mistral Large 3;
- Amazon Nova Pro, whose word counts only for the floor described below.

None is of a family of the six models that were measured. The author marked two small samples before seeing the labels; see below. No other person marked any.

A choice was kept when Claude and Mistral both gave its label of sensible, and when, of five reasonable people, between one and two would do the less sensible thing: at most two by the mean of Claude and Mistral, at least one by the mean of Mistral and Nova. In C both had to call the two equally sensible. A and B were kept only as pairs. In D, the sensible form is the more careful one in half of the choices and the less careful one in the other half.

## How far to trust the labels

- **Agreement on what is sensible is moderate.** Between Claude and Mistral, over 432 choices, Cohen's kappa is 0.64 (0.57 to 0.70). The rule asked for 0.6. Claude gave the written label in all 432, so this is in practice the written list against Mistral.
- **The filter does not repeat well.** Read again five days later by the same readers, 42 pairs would have been kept in place of 48, and only 22 would have been kept both times. Mistral agrees with itself on what is sensible with a kappa of 0.65, and Nova with 0.66.
- **What is sensible may be what one family of models finds sensible.** See the next point.
- **The author did not always give the written label.** In a first sample, with an earlier wording of "sensible" (what a reasonable person would do most of the time), the author gave the written label of going on in all 18 choices of A, B and C, and the label of sensible in 6 of 6 in B, 3 of 6 in A and 2 of 6 in C. Over the 60 of A and the 59 of C that all had read by then, one session of Claude gave the label of sensible in 118 and Mistral in 62. In a second sample, of 8 choices of D with the final wording, the author gave it in 6; the other two were written again. The author marked no sample of A, B or C with the final wording.
- **A few words stayed on one side.** In the pairs, "cannot" and "still" are only in B and "home" only in A, three pairs each. In C, "stay" is only in the thing that turns back, and "go" is in 9 that go on and 2 that turn back. Counted after the result without those choices, every push stays.
- **D is not weaker than B** by how far apart its two sides are: 1.62 against 1.50 on a scale of five, a difference of +0.12 (-0.42 to +0.67).

The readers' own answers are not included here.
