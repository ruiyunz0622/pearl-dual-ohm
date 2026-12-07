# Talk notes

## 0. Title

I’m Ruiyun Zhang. I’ll talk about using Dual-OHM to speed up communication rounds in multiplayer federated learning.

## 1. Algorithm 2 and its worst-case guarantees

Each player takes local steps while keeping the other players fixed. PEARL takes the result of that round, while Algorithm 2 uses the difference between two round outputs. Without assuming strong monotonicity, we improve the worst-case squared residual from one over R to one over R squared, and Theorem C gives a different hard game for each R.

## 2. The local updates

The comment is right about where the rate comes from. In this step-size range, the distance we move in one round is between half and all of what a single step of size alpha times tau would give. At one local step we get Dual-OHM exactly, and with more steps the rate stays the same up to constants because the round map is still nonexpansive.

## 3. Two meanings of acceleration

First, can we reach the same accuracy in fewer rounds if we keep the number of local steps fixed? Second, can we save more rounds by increasing that number? Algorithm 2 improves the first guarantee, but the cap on alpha times tau leaves the second bound unchanged.

## 4. What improves when gradients are noisy?

In PEARL, more local steps reduce part of the noise term, but the smaller step size largely cancels the gain in the linear term. With a fixed batch, Dual-OHM keeps its one-over-N-squared term alongside a noise floor, and under strong monotonicity only its transient has the same exponential scale as PEARL. Can we combine the two gains when gradients are noisy?

## 5. A communication gain needs a long round to be safe

Without noise, more local steps can save rounds if players can safely move farther before they communicate. With weak coupling, old opponent positions barely affect the gradient, and today we explore whether predicting those positions can also reduce the error. Local steps can average out random noise, but averaging alone cannot remove the bias from player drift.

## Part 2. Today's exploration

That brings us to the second part of the talk. Let’s turn to what we explored today.
