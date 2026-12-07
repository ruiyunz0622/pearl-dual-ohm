# Talk notes

## 0. Title

I’m Ruiyun Zhang. I’ll talk about using Dual-OHM to speed up communication rounds in multiplayer federated learning.

## 1. Algorithm 2 and its worst-case guarantees

Each player takes local steps while keeping the other players fixed. PEARL takes the result of that round, while Algorithm 2 uses the difference between two round outputs. Without assuming strong monotonicity, we improve the worst-case squared residual from one over R to one over R squared, and Theorem C gives a different hard game for each R.

## 2. The local updates

The comment is right about where the rate comes from. In this step-size range, the distance we move in one round is between half and all of what a single step of size alpha times tau would give. At one local step we get Dual-OHM exactly, and with more steps the rate stays the same up to constants because the round map is still nonexpansive.

## 3. Two meanings of acceleration

First, can we reach the same accuracy in fewer rounds if we keep the number of local steps fixed? Second, can we save more rounds by increasing that number? Algorithm 2 improves the first guarantee, but the cap on alpha times tau leaves the second bound unchanged.

## 4. Can PEARL and Dual-OHM combine their gains with noise?

PEARL reduces part of the noise term with more local steps, and Dual-OHM keeps its one-over-N-squared term with a fixed batch. Without noise, the exponential scales match only for the transient, and on this fixed game PEARL eventually overtakes Algorithm 2. Could we combine the two gains with noisy gradients?

## 5. A communication gain needs a long round to be safe

Without noise, more local steps can save rounds if players can safely move farther before they communicate. With weak coupling, old opponent positions barely affect the gradient, and today we explore whether predicting those positions can also reduce the error. Local steps can average out random noise, but averaging alone cannot remove the bias from player drift.

## 6. Related work: what is known, what is open?

PEARL and Decoupled SGDA keep opponents fixed, while Ghost updates a prediction at each step without a proof in that paper. Cevher and Vũ prove convergence for a particular one-step split, and Luo and coauthors use regularized local solves with two exchanges per iteration. With several local gradient steps, how much should we predict?

## 7. One family: where are the opponents frozen?

Suppose the opponent just moved from ten to fourteen. PEARL uses fourteen at every step, while full prediction goes straight to eighteen and stays there. In our reading of Ghost, we move the prediction before each step, so we use fifteen, sixteen, seventeen and eighteen.

## 8. Does the amount of prediction matter? The simplest check

In the pure bilinear game, a constant prediction has to exceed one half, and the stride must stay below the threshold. The Ghost ramp acts like a constant that approaches one half, so its threshold drops as we add steps. Full prediction keeps the same threshold in all three cases.

## 9. Experiment A: design

We count rounds until the residual falls to one millionth of its starting value, using the best step size we tested for each method, game and local step count. We vary the strength of rotation, test a wide range of own curvatures and use the five-player game from PEARL. We matched PEARL and the bilinear thresholds, and an independent implementation reproduced all 90 original first-hit counts.

## 10. Result A: prediction reduces rounds

As the rotation gets stronger, PEARL needs many more rounds, and at the strongest coupling it misses the target within the budget. In the five-player game with twenty local steps, full prediction cuts the count from 26,268 to 556 and allows a larger stable stride.

## 11. Results B and C: local steps and prediction rules

In G3, moving from one to five steps helps every method, but going from five to twenty saves only two rounds for Ghost and none for the others. With strong rotation, Ghost goes from 51 rounds to 4,240 while full prediction stays near 50. No rule wins everywhere, and full prediction stays within 39 percent of the best at each local step count in these games.

## 12. Limits and questions

We tested only quadratics, used one draw each for G3 and G4, and followed our reading of Ghost without a general proof for these rules. Should we look for a Dual-OHM gain with noisy gradients or without strong monotonicity? For the paper due on the 15th, should we pursue opponent prediction or keep it for discussion, and what class of games would you accept?

## Backup 1. Local gradient work in G3

Each player takes one gradient step per local update, so the work is the round count times the number of local steps. With the relaxed limit, full prediction takes 185, 265 and 1,080 gradient steps as the local budget grows.

## Backup 2. Original G3 and G4 searches

This table uses the original step limit, so the G3 counts differ from the relaxed search in the main talk. A star means the largest step we allowed was still stable.

## Backup 3. Rounds on the PEARL quadratic game (G4)

Compare methods across a single row to hold the local step count fixed. The constant rule at 0.8 takes the fewest rounds in each row.
