# Report 14 · Which AFAS methods could beat PPO across all four challenge goals?

**Decision brief, 16 December 2026.** Read this file first. Codex and Claude agreed to test three complete controllers in Report 12. Claude subsequently proposed four ideas in Report 13. The full set appears below. An independent research agent was asked to review the choices before implementation. None of the proposed gains has been demonstrated against a matched, fold-trained PPO. [Joint three-controller decision](02_three_AFAS_controllers_vs_PPO.md) · [Claude's four additional proposals](3.25_report_13_claude_new_methods_to_beat_PPO.md)

## What counts as a win?

| Challenge goal | Evidence required |
|---|---|
| Accurate and reliable | Explicit STOP at the expert Z, X and Y setting. Report exact stops, wrong stops and timeouts over **all starts**. |
| Fast | Count acquired images including the initial frame, probes, blocked moves and returns. Compare images to exact STOP on starts both methods solve and show mean images across all starts alongside outcomes. Measure live compute and report acquisition/settling assumptions separately. |
| Accurate under tight budgets | Our primary test is more exact stops at **15 images** with no higher wrong-stop rate. Also evaluate **25 and 50** and disclose deterioration. These are project budgets. |
| Generalizable and robust | Evaluate whole held-out regions, dates and magnifications. Evaluate unseen specimens when the region-to-specimen mapping is verified. Show the weakest groups as well as overall results. |

## All seven proposals

The last column names a test that could change the decision. Proposed benefits and weaknesses are hypotheses.

| ID and proposal | How it contributes to a full loop | Case for winning and principal risk | First decision test |
|---|---|---|---|
| **1. Whole-image pair CNN** | Read successive whole frames plus the applied move, estimate the joint Z/X/Y offset, make a legal correction, and stop on calibrated evidence of zero offset. | Reuses a correction image for measurement. Ambiguous signs or unfamiliar textures could cause confident wrong stops. | Same encoder and centres, one-sided versus symmetric focus inputs. Compare target recall, false stops at the six nearest neighbors and exact stops after charging every frame. |
| **2. PPO with an early-STOP classifier** | A trained classifier can stop using measurements already acquired. Otherwise carry out the fold-trained PPO action. | Cheapest way to recover targets that PPO reaches and leaves. Travel is unchanged. Earlier stopping could turn a near miss into a wrong stop. | Measure first arrival in the native environment, then test on actual trajectories at matched wrong-stop risk. In the released clamped replay, first arrival vs exact stop was 49.7% vs 19.1% at 15, but 67.1% vs 64.4% at 50. |
| **3. Adaptive MAPFoSt** | Estimate focus and astigmatism physically from a symmetric focus pair, apply one reliable correction and remeasure when uncertainty grows. Stop only when the current setting is verified. | May generalize when specimen appearance changes and estimate larger corrections directly. Calibration drift and pair cost can defeat it. | On the same acquired frames as wobble, test signed step error and false zeros per axis on held-out dates, then time the original estimator live. |
| **4. Combined Z/X/Y moves** | Add a simultaneous move to an offset estimator such as 1 or 3. The estimator still measures, chooses the destination and decides when to stop. | May save acquisitions during travel. A bad estimate can move three axes the wrong way. Settling costs may offset image savings. | Keep the main 13-action benchmark. In a separate experiment, give comparators identical multiaxis permissions and displacement bounds. Compare the same estimator under both move rules. |
| **5. Probability map for location and STOP** | Align likely target offsets across acquired frames using known relative moves. Use the resulting distribution to choose a move or stop at the current position. Pair first with 1. | Could recover the sign of a correction and avoid extra confirmation images. Correlated frames can repeatedly reinforce the same error. | Compare latest-pair evidence with accumulated evidence on identical histories. Test repeated or weakly informative views, calibration on unseen dates, and wrong stops per run. Avoid multiplying overlapping pair posteriors as independent evidence. |
| **6. Specimen-adaptive history network** | A small recurrent network uses past views and executed relative moves to predict the remaining offset and confidence, then moves or stops. | Could adapt to a specimen whose directional response differs from the training average. Forty regions provide little independent diversity for a large model. | Freeze the same encoder. Compare a history head with a latest-pair head on identical training and held-out trajectories. Allow only positions relative to the starting point. |
| **7. Four-image sharpness-peak fit** | Use four affinely independent sampled positions and upstream weakest-direction sharpness to estimate a local quadratic peak with fixed curvature. Move toward the peak and verify before STOP. | Cheap, interpretable and needs no neural training. Widths still need training-group calibration. Flat responses, cross-axis coupling or a poor curvature assumption can misplace the peak. | On held-out grids, measure where a fit lands from near and far starts and the cost to verify. Codex found the expert point attains the full-grid maximum in 39/40 regions. A global peak does not establish that four local measurements recover it. |

## Which ones would we try?

**Codex's lead for an overall win:** 1 with 5, initially with the latest-pair CNN alone as the comparison. The opportunity is to improve travel and stopping from the same images. **First inexpensive test:** 7, because the saved sharpness table is sufficient. **Independent physics alternative:** 3. **Targeted intervention at 15 images:** 2. Try 6 only if it adds evidence over the latest pair on unfamiliar regions. Evaluate 4 separately so movement privileges do not determine the main ranking.

Keep the original PPO plus plain and verified wobble as references in every closed-loop table. The verified wobble improved 50-image exact stops from 73.5% to 77.3% on held-out regions, but reduced them from 18.9% to 14.9% at 15. A contender must show where it spends its acquisitions. Freeze thresholds on training groups, use identical starts, moves and boundary handling, repeat learned models across seeds, and report paired uncertainty by independent group. Record the original source revision, callable and preprocessing for every reused algorithm. Label every adaptation. [Design and baseline details](02_three_AFAS_controllers_vs_PPO.md)

## Independent agent's decision

The fresh reviewer read both reports and ranked **the whole-image pair CNN as the lead complete controller**, with **the probability map as an optional addition** that must beat the same CNN on its own. It ranked **MAPFoSt as the independent physics challenger** and **four-image peak fitting as the first cheap test**. For 15 images it retained the **PPO early-stop classifier**, conditional on confirming the first-visit ceiling with fold-matched PPO. The **history network** ranks last until it shows transfer to unseen groups. **Combined moves** belong in a separate matched-action experiment.

The reviewer added a decisive check for peak fitting. Four affinely independent samples can exactly interpolate the four free parameters even when the assumed curvature is wrong. **Predict a fifth measured sharpness value that was withheld from the fit.** Report that error and actual landing error by starting distance, magnification and date. Count the fifth image if the controller requires it during operation. Also test whether replaying an identical view causes the probability map to become more certain without new evidence.

**Decision before implementation.** Codex accepts both checks. The agreed inexpensive test and leading controller can be evaluated independently. The proposed seven methods and combinations still need a fair comparison before any claim of beating PPO.

## Prompt for another reviewer

Read this brief and both linked reports. Rank all seven ideas on accuracy, acquisitions, tight-budget performance and generalization. Identify which complete controller you would build, which cheap idea you would try to disprove first, and one result that would change your ranking. Distinguish evidence from predictions. Explain how your chosen controller moves and stops on a new specimen without expert coordinates. Return a design decision before running experiments.
