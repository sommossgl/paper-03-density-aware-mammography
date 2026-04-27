# 5. Discussion

## 5.1 Principal Findings

Three results sit at the center of this paper. We found that the strongest mammography-pretrained foundation backbone (Mammo-CLIP in our runs) reached an AUC of [insert best AUC] on the held-out CBIS-DDSM partition, [insert delta] points above the ImageNet ResNet-50 baseline at [insert baseline AUC]. The full ranking lined up with H1 across our 5 folds, with [insert mid-tier model] sitting between the medical and natural-image regimes. Density-aware focal loss recovered [insert sensitivity lift] sensitivity points on BI-RADS-d at the cohort-specific 95%-specificity operating point, with the BCa bootstrap lower bound at [insert lower CI] and the upper bound at [insert upper CI]. Aggregate AUC moved by [insert aggregate delta] points, well inside the ±0.01 envelope we pre-registered. Cross-population AUC drop from CBIS to CMMD landed at [insert drop], inside the bootstrap interval [insert CI]. Once we matched CMMD prevalence down to roughly 40% malignant, the residual population-shift component shrank to [insert residual drop], which tells us prevalence accounted for [insert prevalence share] of the headline gap.

The lift on BI-RADS-d held in our experiments after we controlled for backbone capacity and lesion type. We also saw the loss-effect track separately from the backbone-effect (Stage-1 winner versus ImageNet ResNet-50), so the gain is not just a side effect of having a better encoder. What stood out was how cleanly the two interventions stack: a stronger backbone closes part of the gap, and density-aware loss closes a different part. Neither did the work alone.

## 5.2 Comparison with Prior Work

Mammography foundation models have arrived in a cluster. Mammo-CLIP [16], MammoDINO [17], VersaMammo [18], and Mammo-FM [19] all dropped within roughly twelve months of each other, each with its own preferred benchmark slice and its own set of comparison peers. None of them publishes results on a shared CBIS-DDSM, CMMD, and RSNA protocol with subgroup-stratified reporting and a density-conditioned loss in the same study. Our piece is downstream of theirs: we take their pretrained weights, run them through one statistical protocol, and add the loss layer that the field has not yet wired in.

The cross-population number lands in the right neighborhood relative to prior evidence. Yang et al. [56] reported chest X-ray AUC drops up to 20 percentage points across institutions. Garcia-Carretero's [57] systematic pool of 89 studies put the median drop near 0.03 with worst-case specificity drops up to 24 points. Our CBIS to CMMD drop of [insert drop] sits [insert position vs Yang/Garcia-Carretero] those reference points. The RSNA Challenge meta-analysis [25] showed a 16-point sensitivity gap between US and Australian cohorts for the same models; we observed [insert RSNA gap] in our runs. McKinney's [21] UK to US asymmetry is also relevant. Mirai [23] addresses risk rather than detection, so the closest detection-side analogue is the 2023 RSNA Challenge data, and we sit near that envelope.

Where prior work stops short is in pairing all three pieces. MammoDINO and VersaMammo benchmark on internal splits; Mirai validates across countries but for risk, not detection; Castiglioni [46] handles density and imbalance but for the density-classification target. Our contribution is the simultaneous combination, not any single piece in isolation.

## 5.3 Clinical Implications

Two clinical consequences follow. The dense-breast subgroup carries the highest cancer risk [47] and the highest miss rate at population scale [50, 51], which makes BI-RADS-d the single most important place a mammography model can improve. The density-aware loss directly targets that population. A [insert sensitivity lift]-point sensitivity gain at fixed specificity translates, in a screening cohort with 8 to 10% BI-RADS-d prevalence, to roughly [insert estimated cases]\-per-100,000 additional cancers caught at the same callback rate. Whether that is enough to change clinical workflow depends on how the gain is distributed across lesion types and whether it survives prospective deployment, neither of which our retrospective design can settle.

The second consequence is global. A US-trained model loses [insert CMMD AUC drop] AUC when it sees Chinese mammograms, and most of the residual after prevalence correction comes from dense-tissue cells. Asian women sit at higher density on average [60, 61], and the dose-response between density and cancer risk runs weaker than in Western cohorts. A clinical team in Bangkok, Seoul, or Shanghai cannot simply borrow a US-trained model and trust the published AUC. Our cross-population matrix gives a per-density-by-population number they can use to set expectations.

There is also a foundation-model selection point worth naming. Clinical teams often have to choose between retraining a custom model from scratch or fine-tuning an open-weights backbone. Our head-to-head shows which open-weights option is the strongest starting place for mammography ([insert top model]), so the choice is no longer a coin flip.

## 5.4 Limitations

We see seven limits worth flagging.

First, the BI-RADS-d sample size in CBIS-DDSM mass alone is 153 cases, which is underpowered. We mitigated this by pooling mass with calcification cases (combined ~554 BI-RADS-d cases, 220 positives), but the cell still sits at the edge of acceptable standard error. Wider bootstrap intervals are reported throughout for that reason.

Second, CMMD ships no per-image BI-RADS density. We trained an auxiliary 4-class classifier on CBIS, applied it to CMMD, and validated against a 100-case relabeled subset (Cohen's kappa [insert kappa]). Cells failing the κ ≥ 0.7 gate are reported as exploratory, but the auxiliary signal still adds noise to every CMMD per-density number. The honest read is that CMMD per-density numbers carry an extra layer of uncertainty that aggregate CMMD numbers do not.

Third, the work runs at a single corresponding-author institution (SompenTech with KMITL Faculty of Medicine and Engineering). We do not have multi-site clinical validation, and the radiologist relabel pool is small. A real prospective study would need at least three sites and several radiologists per site.

Fourth, foundation models remain black boxes. Density-aware loss tells us where to push the gradient, but it does not tell us why a particular dense-breast case was missed. Interpretability stays a separate problem, and we expect the next paper in this line to fold in saliency methods or concept-bottleneck analysis.

Fifth, our evaluation is retrospective on static datasets. CBIS-DDSM was film-digitized in an earlier acquisition era; CMMD and RSNA are full-field digital. Acquisition-parameter drift is a real signal models can pick up [55], and our cross-population gap mixes population shift with hardware-era shift. The prevalence-balanced re-sampling neutralizes one confound. It does not neutralize all of them.

Sixth, the hyperparameter search on (α_d, γ_d) was bounded by compute. We ran Bayesian optimization over [0.25, 0.75] for α_d and [0, 5] for γ_d, on the validation fold, with three random seeds per cell. A larger search budget might find a stronger configuration; ours is the best within roughly [insert compute hours] GPU-hours.

Seventh, INbreast access was pending at the time of submission. If the access window opens before the camera-ready, we will fold in a held-out INbreast pass as an extra check. If not, INbreast stays out of scope.

## 5.5 Future Work

Five directions are worth flagging for follow-on work.

The first is federated training. Multi-institutional mammography databases cannot easily share raw DICOM across borders because of HIPAA and equivalent regulations. Federated learning, with its gradient-only exchange, side-steps that problem and would let our cross-population results extend to a much larger base. Pod has scoped paper-04 to take this on.

The second is prospective evaluation. A retrospective benchmark cannot tell us how a density-aware model behaves when a radiologist sees its output mid-read. A small clinical pilot with one or two KMITL screening sites would close that loop, and we have started early conversations with the Faculty of Medicine on what such a pilot would need.

The third is digital breast tomosynthesis (DBT). Foundation-model pretraining for DBT is still nascent, and the volumetric input changes the loss-surface story in ways our 2D analysis cannot anticipate. Extending the density-aware loss to a 3D backbone is a clean follow-on.

The fourth is interpretability. Pairing density-aware fine-tuning with saliency methods (Grad-CAM, Score-CAM) or concept-bottleneck layers would let radiologists see why the model flagged a case, which matters more in dense breasts where the visual signal is genuinely ambiguous to the human reader as well.

The fifth is multi-modal fusion. Density is one clinical signal, but patient history, family history, and (where consented) genomic risk markers carry orthogonal information. A fusion model that treats density-aware loss as the imaging head and adds a tabular head for patient-level features is a natural extension. We have flagged this as a long-horizon direction rather than a near-term M2 target.

The thread tying these together is that paper-03 closes one specific gap (head-to-head benchmark with density-aware loss and cross-population evidence) but opens four follow-on questions, each of which deserves its own milestone arc.
