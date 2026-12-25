# Method

## Games and equilibria

A game has a table $u_i(s_1, s_2, \dots)$ for each player $i$. With a mixed profile $x$, a strategy $a$ gives the player on average $u_i(a, x_{-i})$, where $x_{-i}$ is what the others do. The regret is the most that a player can win by changing alone:

$$r = \max_i \left[\max_a u_i(a, x_{-i}) - u_i(x)\right]$$

A profile with $r = 0$ is an equilibrium [1]. Every result has its `regret`, so you can always check it.

**All of them, two players.** With payoffs above zero, the equilibria are pairs of corners of the polytopes

```math
P = \{x \ge 0,\ B^T x \le 1\}, \qquad Q = \{y \ge 0,\ A y \le 1\}
```

where each strategy is not played, or is a best answer. `equilibria` finds all the corners, and then all the pairs with a product of matrices. If a game has an infinite number of equilibria, they are lines or faces, and you get their corners. The number of corners grows very fast, so the limit is about 12 strategies for each player.

**One, two players.** `equilibrium` uses the paths of Lemke and Howson [2]. The ties are broken always in the same order, to avoid cycles. A few paths are very long, so it first tries all of them with few steps. If one player wins what the other one loses, a linear program is faster.

**One, more players.** It follows the quantal response from random play to no mistakes [3]. When it is near the end, it takes the strategies that are still played and solves their equations with the method of Newton. The regret at the end is about $10^{-16}$ times the payoffs. In 600 random games of 3 and 4 players the path was never lost, but there is no proof for all the games: if it is lost, you get an error and not a wrong result.

`equilibrium` does not say if there are other equilibria.

## People

`People` is for a game that they see for the first time. The payoffs in cents have a value $v = |u|^r$, with the sign of $u$. There are two kinds of people:

- The selfish ones only look at their own value.
- The team looks at the mean value of all the players minus $f/2$ times the mean difference between two of them. For two players it is $`\tfrac12\left(v_1 + v_2 - f\,|v_1 - v_2|\right)`$.

Each one thinks that the others are of the same kind, and that they choose at random in the first step. In each step they answer to the step before with

```math
x_i(a) \propto \exp\left(\lambda\,\frac{v_i(a, x_{-i})}{d_i^{\,s}}\right), \qquad d_i = \text{mean over the pairs } a, b \text{ of } \sum_{x_{-i}} x_{-i}\left|v_i(a, x_{-i}) - v_i(b, x_{-i})\right|
```

The others have the precision of `belief`, and the last step uses their own one. Two steps are enough: with three the error does not change.

**The fit.** `fit` finds the maximum of the likelihood of the choices, with least squares: each residual is the square root of one term of the deviance. The errors use each game as one piece of evidence, so they are also right when the model is not perfect. `share` goes from 0, a player at random, to 1, a model that knows the real probabilities. We do not see them, only the choices of some people, so their entropy has the correction of Miller and Madow [9].

**How I chose it.** I tried about 40 variants: risk, mistakes, levels, altruism, envy, and different kinds of people. The first nine saw all the games, and the others only 80 % of them. The other 20 % was only for the last test, and the error there is 0.0068. An earlier version had a habit of choosing the first row. It was not real: in that file the first row is usually the best one for the other player, and with two kinds of people the habit disappears.

I also trained the neural network of the article, with three layers of 300 neurons, in the same ten groups of games. Its error is 0.0065 and the one of `People` is 0.0069. The difference is 0.0004 ± 0.0004.

**Limits.** The people of the fit are adults of the United States on the internet, with payoffs from 1 to 50 cents. In a laboratory with students the team is much smaller, so fit your own people if you can. It does not know what they learn after several rounds.

**Incentives.** `incentives` looks for the payments with the smallest mean cost such that each player does what you want often enough. Paying more can cost less, because an insurance is paid less often, so there are several valleys. It uses differential evolution, always with the same random numbers. In 149 random games, none of 90 000 random promises for each one was cheaper.

## Mistakes

In the quantal response equilibrium [3] the probability of each strategy is

$$x_i(a) \propto e^{\lambda u_i(a, x_{-i})}$$

and $\lambda$ is the precision, in 1/(units of the payoffs). With $\lambda = 0$ all is random. This is what people do after many rounds. There can be several solutions. `quantal_response` gives the one that is joined to the random play, that is the usual one in experiments. It follows the curve by its length and not by $\lambda$, because the curve can go back.

## In turns

A `Tree` has all the ends of the game, and which moves go to each one. All the turns that a player cannot distinguish are one place, and the player does the same in all of them. The players do not forget what they did.

**If they see everything**, `equilibrium` goes from the last turns to the first one. If two moves are as good, it takes the first one.

**If one wins what the other loses**, it is a linear program with one number for each move [10], and not for each plan. A plan says what to do in every turn, and there are too many of them.

**If not**, it follows the mistakes, as with a table. Now each player makes them in each turn [11]. With $\pi(z)$ the probability of the end $z$, a move $a$ gives

```math
u(a) = \frac{\sum_{z \ni a} \pi(z)\,u(z)}{\sum_{z \ni a} \pi(z)}, \qquad \frac{\partial u(a)}{\partial \ln p(b)} = \frac{\sum_{z \ni a,b} \pi(z)\left[u(z) - u(a)\right]}{\sum_{z \ni a} \pi(z)}
```

Everything is possible until the end of the path, so what a player thinks in a turn that is almost never reached is well defined, and nobody can use an empty threat. In 1459 random games of 2 and 3 players it found the equilibrium in 1456, and in the other 3 it gave an error.

## Groups that share

`Coalitions` has a table with what each group wins, so it is for 20 players or less. The value of Shapley is a sum over all the groups. For the nucleolus, a linear program makes the largest complaint as small as possible, fixes the groups that cannot do better, and repeats. Only some groups are in the program, and the others come in if they complain more. It is for about 15 players.

In `voting_power` each member arrives at a random time between 0 and 1. The probability that a member changes the result is a polynomial of the time, and the integral of Gauss is exact.

## From growth to a game

If each strategy grows as $w_a = \sum_b A_{ab} x_b$, with $x_b$ the share of each one, then $A$ comes from least squares, one row for each strategy. The errors come from the distance of each point to the line [12], because some mixtures have more noise than others. `outcomes` draws many games with these errors, and counts how each one ends.

It does not know if the lines should be curves, or if the cells also grow slower when there are many. Look at the points before you believe the numbers.

## Agreements and dominance

In a correlated equilibrium [4] someone draws a profile with the probabilities $p(s)$ and tells each player only their part. Nobody wins by doing another thing:

$$\sum_{s_{-i}} p(a, s_{-i})\left[u_i(b, s_{-i}) - u_i(a, s_{-i})\right] \le 0 \quad \text{for all } i, a, b$$

These are linear conditions, so `correlated` finds the best one with a linear program. `undominated` also uses one, to look for a mixture that is better than a strategy against everything.

## Very large populations

The share $x_a$ of each strategy follows the replicator equation [5]

$$\dot x_a = x_a\left[(Ax)_a - x^T A x\right]$$

`rest_points` solves the linear equations of each group of strategies, and finds how fast a small change grows with the eigenvalues of the slope, only for the changes that keep $\sum x_a = 1$. If the largest one is 0, the linear equations cannot say if it is stable.

## Finite populations

There are $N$ individuals, and $j$ of them have the new strategy. Everyone plays with everyone except themselves:

$$\pi_A(j) = \frac{(j-1)a + (N-j)b}{N-1}, \qquad \pi_B(j) = \frac{jc + (N-j-1)d}{N-1}$$

In each step one individual appears and one disappears. With `rule="moran"` the parent is chosen in proportion to $e^{\beta\pi}$, and the one that disappears at random. With `rule="fermi"` one individual looks at another one, and copies it with the probability $1/(1 + e^{-\beta\Delta\pi})$. A generation has $N$ steps.

With several games $\sigma$, the population moves with the present one, and then the game changes with the probability $\mu_{\sigma\sigma'}$, as in Ashcroft, Altrock and Galla [6]. The probability $\phi_{j\sigma}$ that the new strategy wins follows

$$\phi_{j\sigma} = \sum_{\sigma'}\mu_{\sigma\sigma'}\left[\omega^+_{j\sigma}\phi_{j+1,\sigma'} + \omega^-_{j\sigma}\phi_{j-1,\sigma'} + (1 - \omega^+_{j\sigma} - \omega^-_{j\sigma})\phi_{j\sigma'}\right]$$

with $\phi_0 = 0$ and $\phi_N = 1$. If $P$ has the steps of this walk without its ends, the mean time when the new strategy wins is

$$t = \frac{(1 - P)^{-1}\phi}{\phi}$$

These probabilities can be very small, and the usual methods lose their digits in the subtractions. The package removes the states one by one and only adds, multiplies and divides positive numbers [7]. A probability of $5 \times 10^{-67}$ has 11 good digits.

With mutations, `stationary` finds how often each $j$ is seen, with the same method. If they are very rare, there is almost always only one strategy, and `long_run` uses a walk between them, with the probabilities of fixation [8].

## What it does not do

- Learning: how the players change after each round.
- Games in turns with several equilibria: it gives only one. For all of them, write a small game as a table with `Tree.game`.
- Populations where each one only plays with its neighbours, or games of more than two players in a population.
- All the equilibria of three or more players.

## References

1. J. F. Nash, [Equilibrium points in n-person games](https://doi.org/10.1073/pnas.36.1.48), Proc. Natl. Acad. Sci. 36, 48 (1950).
2. C. E. Lemke, J. T. Howson, [Equilibrium points of bimatrix games](https://doi.org/10.1137/0112033), J. Soc. Ind. Appl. Math. 12, 413 (1964).
3. R. D. McKelvey, T. R. Palfrey, [Quantal response equilibria for normal form games](https://doi.org/10.1006/game.1995.1023), Games Econ. Behav. 10, 6 (1995).
4. R. J. Aumann, [Subjectivity and correlation in randomized strategies](https://doi.org/10.1016/0304-4068(74)90037-8), J. Math. Econ. 1, 67 (1974).
5. P. D. Taylor, L. B. Jonker, [Evolutionary stable strategies and game dynamics](https://doi.org/10.1016/0025-5564(78)90077-9), Math. Biosci. 40, 145 (1978).
6. P. Ashcroft, P. M. Altrock, T. Galla, [Fixation in finite populations evolving in fluctuating environments](https://doi.org/10.1098/rsif.2014.0663), J. R. Soc. Interface 11, 20140663 (2014).
7. W. K. Grassmann, M. I. Taksar, D. P. Heyman, [Regenerative analysis and steady state distributions for Markov chains](https://doi.org/10.1287/opre.33.5.1107), Oper. Res. 33, 1107 (1985).
8. D. Fudenberg, L. A. Imhof, [Imitation processes with small mutations](https://doi.org/10.1016/j.jet.2005.04.006), J. Econ. Theory 131, 251 (2006).
9. G. A. Miller, Note on the bias of information estimates, in Information Theory in Psychology, Free Press (1955).
10. D. Koller, N. Megiddo, B. von Stengel, [Efficient computation of equilibria for extensive two-person games](https://doi.org/10.1006/game.1996.0051), Games Econ. Behav. 14, 247 (1996).
11. R. D. McKelvey, T. R. Palfrey, [Quantal response equilibria for extensive form games](https://doi.org/10.1023/A:1009905800005), Exp. Econ. 1, 9 (1998).
12. J. G. MacKinnon, H. White, [Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties](https://doi.org/10.1016/0304-4076(85)90158-7), J. Econom. 29, 305 (1985).
