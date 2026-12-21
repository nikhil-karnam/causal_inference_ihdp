# Causal Machine Learning

## Introduction

The topic of this research is whether machine learning can help predict the effect of treatments. In psychology, econometrics, and related fields, a treatment effect is defined as the difference between a person's outcome with the treatment and their outcome without the treatment (Rubin, 1974).

In a between-subjects experiment with two groups, one received the treatment and one did not. The simplest way to measure the treatment effect is to subtract the average outcome of one group from the other. This gives a sound result if both groups have the same baseline outcome (the outcome before the experiment), because all the difference between the groups can be attributed to the treatment. In randomized controlled trials, randomization ensures that, as the participant size grows, the two groups have equal baseline outcomes (Illowsky & Dean, 2023).

However, with observational data, the baseline outcomes may differ across groups. For example, participants who choose to take a multivitamin may have better baseline health because they pay more attention to their health in the first place. Part of the difference in health outcomes between the groups then comes from the higher baseline, not just from the vitamin itself. This throws off the estimated treatment effect of the vitamin.

The goal of causal machine learning is to improve estimates of treatment effects in observational data, with the help of participant background traits or covariates (Künzel et al., 2019). The methodology will be discussed in the next section.

## Methods

The IHDP (Infant Health and Development Program) benchmark created by Hill (2011) was used as the dataset. The program was a randomized trial in 1985 that tested whether home visits, childcare, and parent support groups improved the cognitive test scores of premature, low-birth-weight infants. This dataset was later modified by Hill to exclude nonwhite mothers from the treated group. Social and economic disadvantages at the time lowered the scores of nonwhite participants, and the treated group in Hill's dataset is left with a higher baseline outcome on average. The real test scores were also replaced with computer-generated ones, so each child's true treatment effect is known. IHDP is therefore a classic dataset used to benchmark causal machine learning models.

The dataset has 747 children (139 treated, 608 control) described by 25 covariates of the child and parents. Rather than comparing the averages of the two groups, each participant is compared with themselves: a predicted outcome given the treatment and a predicted outcome without the treatment, both predictions estimated from the covariates using machine learning. Then, each individual's treatment effect is computed as the difference between these two outcomes. This is known as a conditional average treatment effect (CATE) estimate, where "conditional" means each estimate depends on that participant's covariates. The method itself is called a T-learner (Künzel et al., 2019).

In the T-learner, two random forest regressors were trained, 200 trees each: one on treated participants and one on untreated participants. The models were trained on 672 participants/rows in a training dataset. The models were then used to predict outcomes on 75 new rows of a test dataset, to avoid overfitting.

Accuracy was measured with PEHE, defined as √[(1/n) Σᵢ (τ̂ᵢ − τᵢ)²], where n is the number of participants, τᵢ is a participant's true effect, and τ̂ᵢ is their estimated effect. A lower score means the estimated treatment effects are closer to the true treatment effects. The T-learner's PEHE score was compared to a simple baseline, the average outcome of the treated group minus the control group. This test was repeated for 100 experimental replications. Joblib parallel processing across replications was used to reduce training time 16x with 24 CPU cores (5.3 minutes to 20 seconds). Due to skewed PEHE distribution, a Wilcoxon signed-rank test was used to determine whether there is a significant difference between the performance of the T-learner and the simple baseline.

Heterogeneity analysis on the CATE estimates was also included, following the framework of Chernozhukov et al. (2018). This analysis has three steps: validating the spread of CATE estimates using a weighted least squares regression (Best Linear Predictor), sorting participants based on CATE estimates and grouping them into quintiles to test whether the groups' average estimates differ significantly (GATES), and determining for each covariate if there is a significant difference between the most responsive and least responsive groups (Classification Analysis).

Lastly, Qini (uplift) curves were plotted to visualize the cumulative gain in treatment effect as the most responsive participants are treated first. For each fraction treated, the median cumulative gain across the 100 replications was taken, and the area under the T-learner's median curve was compared with that of a perfect ranking based on true treatment effects.

## Results

The T-learner achieved a significantly lower median PEHE than the baseline (1.10 vs. 2.52; Wilcoxon signed-rank test, p < .001).

![PEHE per Replication, Histograms Demonstrate a Skewed Distribution](figure1_pehe.png)

*Figure 1.* PEHE per Replication, Histograms Demonstrate a Skewed Distribution

The BLP heterogeneity coefficient was significant and close to 1 (β₂ = 1.047, p < .001), indicating that the variation in the estimated treatment effects matched that of the true treatment effects.

On the uplift curve, the T-learner's area was 383.0, compared to 441.7 for a perfect ranking, so it captured about 87% of the best possible gain. The perfect curve treats participants in order of their true effects, the best possible order, so any model that makes even small ranking errors will fall slightly below it. The T-learner's curve stayed close to the perfect curve at every point and well above random treatment, which predicted a linear growth because it assigns the same average treatment effect to everyone.

![Qini (Uplift) Curves](figure2_qini.png)

*Figure 2.* Qini (Uplift) Curves

## Discussion

The T-learner estimated individual treatment effects more accurately than a simple difference in means, and the spread in its estimates matched the true spread in treatment effects. Ranking participants by these estimates recovered most of the gain possible under a perfect ranking.

A treatment can be many things: a government policy, a clinical intervention, or a product change, such as Uber testing a new subscription on its users, where randomization is often impractical and only observational data are available. In these settings, uplift curves can guide rollout by treating the most responsive participants first and stopping when the budget does not justify more treatment. Both curves peak at about 90% of participants treated and decline afterwards, meaning that the treatment actually lowered outcomes for the least responsive participants. Therefore, stopping early both saves resources and avoids harm.

## Future Directions

The T-learner is one of the simpler models for causal inference, and neural networks have been sought out to improve these estimates. Because the T-learner trains two separate models, each group has less data to learn from. TARNet (Shalit et al., 2017) addresses this with one neural network whose shared layers learn from both groups before splitting into treated and untreated heads. Dragonnet (Shi et al., 2019) adds a third head that predicts the probability of receiving the treatment (the propensity score) and uses it in a custom loss function to correct for bias. These models would be interesting to benchmark.

## References

Chernozhukov, V., Demirer, M., Duflo, E., & Fernández-Val, I. (2018). *Generic machine learning inference on heterogeneous treatment effects in randomized experiments* (NBER Working Paper No. 24678).

Hill, J. L. (2011). Bayesian nonparametric modeling for causal inference. *Journal of Computational and Graphical Statistics, 20*(1), 217–240.

Illowsky, B., & Dean, S. (2023). *Introductory statistics* (2nd ed.). OpenStax. https://openstax.org/details/books/introductory-statistics-2e

Künzel, S. R., Sekhon, J. S., Bickel, P. J., & Yu, B. (2019). Metalearners for estimating heterogeneous treatment effects using machine learning. *Proceedings of the National Academy of Sciences, 116*(10), 4156–4165.

Rubin, D. B. (1974). Estimating causal effects of treatments in randomized and nonrandomized studies. *Journal of Educational Psychology, 66*(5), 688–701.

Shalit, U., Johansson, F. D., & Sontag, D. (2017). Estimating individual treatment effect: Generalization bounds and algorithms. *Proceedings of the 34th International Conference on Machine Learning*.

Shi, C., Blei, D. M., & Veitch, V. (2019). Adapting neural networks for the estimation of treatment effects. *Advances in Neural Information Processing Systems, 32*.
