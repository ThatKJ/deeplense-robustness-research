# Observational Distribution-Shift Evaluation of a Strong-Lensing Substructure Classifier: Background Noise, Pre-Noise PSF Broadening, and Deflection-Matched Controls (`ML4SCI/DeepLense-AI-Scientist#360` Phase 3)
**Related Upstream Links:** Issue [#360](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/360) | Phase 1 PR [#437](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/437) | Phase 2 PR [#509](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/509) | Follow-up PR [#597](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/597) | Phase 3 PR [#624](https://github.com/ML4SCI/DeepLense-AI-Scientist/pull/624) | Saliency Coordination [#426](https://github.com/ML4SCI/DeepLense-AI-Scientist/issues/426)


## Abstract

Machine learning classifiers trained on simulated strong gravitational lenses are vulnerable both to physical mass/scale covariates and to shifts in imaging nuisance parameters. Extending the paired 7-condition, 2,100-image Model I benchmark in `DeepLense-AI-Scientist` (`#360`) additively to **11 conditions (3,300 images across 100 paired source groups and three classes: `no_sub`, `cdm`, `axion`)**, we evaluate five initialization/optimization seeds (`0..4`) of the repository's search-discovered `cnn_medium_s4` classifier (`2.54M` parameters, `dropout=0.0`, trained on a single fixed 1,800-image nominal split) and a training-only 36-bin radial-brightness ridge baseline (`alpha=10.0`) with zero retraining (`19,800` total predictions; `2,100/2,100` Phase 2 images preserved byte-for-byte).

We separate 100-group paired cluster-bootstrap test uncertainty from 5-seed Student-$t$ optimization uncertainty. Increasing uncorrelated zero-clipped background RMS from nominal `0.01` to `0.02` and `0.03` degrades CNN accuracy from `77.00%` to `60.80%` (`-16.20 pp`, `5/5` seeds negative, test 95% CI `[-18.80, -13.53]`, seed $t$-CI `[-28.33, -4.07]`) and `56.80%` (`-20.20 pp`, `[-22.80, -17.53]` / `[-29.22, -11.18]`), collapsing `cdm` recall to `0.036` at `0.02` before partially shifting toward `no_sub` predictions (`46.2%` share) at `0.03`. Simultaneously, the unmasked radial-brightness ridge baseline saturates 100% (`300/300`) into `axion` under both noise levels (`33.33%`, `-42.33 pp`), which we trace quantitatively to a half-normal zero-clipping background pedestal (`outer r > 45 px`: `7.54 -> 15.03 -> 22.52` counts/px) amplified by small training-split outer-bin standard deviations (`~2.44–2.89` vs `82.45` at the ring) into a net unit-shift logit slope `[+0.1309, -0.6981, +0.5673]`. Conversely, pre-noise Gaussian PSF broadening from `0.087"` to `0.12"` leaves aggregate CNN accuracy statistically near nominal (`76.27%`, `-0.73 pp`), whereas `0.16"` lowers CNN accuracy to `68.47%` (`-8.53 pp`, test CI `[-11.33, -5.53]`) with wide between-seed dispersion (`seed 3` gains `+2.67 pp`; seed $t$-CI `[-17.77, +0.71]` spans zero) and sharp `axion -> cdm` confusion (`304/500`, `axion` recall `0.368`) while ranking separability stays high (`macro_auc = 0.9369`, vs `0.9462` nominal; `ECE(10)` rises `0.0827 -> 0.1306`). Meanwhile, the 3-pixel radial baseline remains nearly invariant to `0.16"` blur (`75.33%`, `-0.33 pp`). On this single simulated Model I recipe and training split, physical ring-deflection matching (`-42.40 pp`, `macro_auc = 0.6136`) and $\pm 5\%$ host-mass perturbations remain larger aggregate CNN degradations than `bkg_003` (`-20.20 pp`) or `psf_016` (`-8.53 pp`).

---

## 1. Scientific Motivation

Neural classifiers for strong gravitational lensing dark-matter substructure—spanning CNNs (Alexander et al., 2020; Diaz Rivero & Dvorkin, 2020), domain adaptation (Alexander et al., 2023; Parul et al., 2025), physics-informed/equivariant networks (Cheeramvelil et al., 2023; Ojha et al., 2024; Batra et al., 2026), and automated neural-architecture search (`DLens`, Salunke et al., 2026)—are typically evaluated on held-out splits drawn from the same simulation recipe as training. Matched-distribution accuracy leaves two critical failure axes unmeasured: (1) whether classifiers exploit global halo mass / Einstein-radius covariance rather than substructure morphology (Geirhos et al., 2020; Diaz Rivero & Dvorkin, 2020; Dhanasingham et al., 2025), and (2) how learned boundaries degrade under isolated shifts in imaging noise and point-spread-function (PSF) resolution (Ćiprijanović et al., 2022; Filipp et al., 2025).

Measuring both axes cleanly inside `DeepLense-AI-Scientist`'s exact Model I pipeline establishes concrete baseline failure behavior and reproducibility tooling prior to cross-architecture comparisons (`#360`) or interpretability attribution (`#426`).

---

## 2. Related Work

- **Lensing substructure classification & nuisance sensitivity:** Alexander et al. (2020) formulated three-class strong-lensing dark-matter morphology classification (`no_sub`, CDM subhalos, vortex/axion substructure) in `lenstronomy`. Diaz Rivero & Dvorkin (2020) highlighted mass-sheet compensation to control effective Einstein radius shifts and flagged PSF and sky-noise robustness as open problems. Alexander et al. (2023) held total mass fixed across classes and demonstrated unsupervised domain adaptation across simulated complexity shifts using ResNet-18 and $E(2)$-equivariant CNNs; Parul et al. (2025) extended domain adaptation to real HSC-SSP lens candidates including spiral-galaxy contaminants. Dhanasingham et al. (2025) modeled multiplane line-of-sight halos alongside negative-convergence deflection controls, while Filipp et al. (2025) used one-parameter-at-a-time shifts to demonstrate posterior bias in neural ratio and posterior estimators.
- **Survey corruptions, synthetic-vs-natural limits & equivariance:** Ćiprijanović et al. (2022) showed Poisson/background depth shifts (`Y1` vs `Y10`) degrade galaxy classifiers trained under the same simulator family. Taori et al. (2020) established that synthetic corruption robustness does not guarantee natural distribution-shift robustness. For candidate inductive biases, Weiler & Cesa (2019), Cheeramvelil et al. (2023), Prasha et al. (2025), and Batra et al. (2026) motivate equivariant and physics-constrained self-supervised encoders (`Lens-LeJEPA`), while Duplinskii et al. (2025) and Sayed et al. (2025) emphasize downstream physical validation over image-only metrics.
- **Statistical variance & self-auditing methodology:** Field & Welsh (2007) formalize cluster-level bootstrapping when observations within groups share latent components. Bouthillier et al. (2021) decompose benchmark variance into data sampling vs. optimization randomness. Within `DeepLense-AI-Scientist`, Salunke et al. (2026) and `docs/AGENT_RELIABILITY.md` establish pairing, strict zero-overlap holdouts, multi-seed intervals, and counterfactual testing against over-claimed mechanisms.

---

## 3. Research Questions

*To separate prior experimental design from post-hoc mechanistic findings:*

### Pre-Specified Benchmark Questions (`#360` Phase 3 Protocol)
1. **RQ1 (Background RMS shift):** How do increased uncorrelated zero-clipped background RMS values (`0.02` and `0.03` vs. nominal `0.01`) alter `cnn_medium_s4` and radial-baseline accuracy, class recall, and prediction stability beyond nominal noise draws (`noise_redraw`), and is degradation consistent across five optimization seeds?
2. **RQ2 (Pre-noise PSF broadening):** How do broader pre-noise circular Gaussian PSFs (`0.12"` and `0.16"` FWHM vs. nominal `0.087"`, spanning HST-like `~0.07"` toward Euclid-VIS-like `~0.14"` angular FWHM scales as order-of-magnitude context without claiming instrument-specific PSF equivalence; STScI WFC3 Handbook; Euclid Collaboration 2026) impact accuracy, class recalls, and ranking AUC?
3. **RQ3 (Observational vs. physical controls):** How do isolated observational degradations compare in magnitude and confusion geometry against physical host-mass ($\pm 2.5\%$, $\pm 5\%$) and deflection-matched (`ring_matched`) controls?

### Post-Hoc Mechanistic Investigations *(Formulated After Observing Phase 3 Failure Patterns)*
4. **MQ1 (Radial noise collapse mechanism):** What combination of simulator clipping and ridge feature standardization drives the radial baseline's `100%` `axion` saturation on `bkg_002` and `bkg_003`?
5. **MQ2 (Preserved AUC vs. decision drift on `psf_016`):** Given `macro_auc = 0.9369` alongside `-8.53 pp` accuracy drop and `0.368` `axion` recall, does `psf_016` miscalibrate probabilities (`ECE`/`NLL`), and what can post-hoc temperature vs. class-bias scaling physically alter?

---

## 4. Experimental Methodology

### 4.1 Paired 11-Condition Dataset Generation & Integrity
Running `scripts/gen_model1_distribution_shift.py --groups 100 --include-observational` in the pinned Python 3.10 simulator environment (`deeplensesim==0.1`, `lenstronomy==1.9.2`, `numpy==1.26.4`, `astropy==5.3.4`, `pyHalo==0.1.0`; `deeplense/lens.py` SHA-256 `ef006070f99f57615601b9ff0bf87a659e8bc67b2b82ba7557b969019c4efc74`) yields `100` paired source groups (`000`–`099`) $\times$ `3` classes $\times$ `11` conditions = **3,300** `(150, 150)` `float32` count arrays (`0.05"`/px; `manifest_sha256` `a36f093244522606768c140f8afbae059ca3afda2a7d6573f5d2233a9b82befe`). All `2,100` Phase 2 legacy-condition `.npy` files match the original benchmark byte-for-byte (`2,100/2,100` SHA-256 matches).

Within each group $g \in \{0..99\}$, four deterministic `SeedSequence([360, 2, g])` streams (`lens`, `source`, `observation`, `redraw`) fix lens parameters, source galaxy profile, substructure realization, and log-uniform exposure ($10^{\mathcal{U}(3, 3.5)}$):
- **Phase 1–2 controls (7):** `nominal` ($10^{12}\,M_\odot$, `0.01` RMS, `0.087"` FWHM), `mass_095`/`0975`/`1025`/`105`, `ring_matched` (scales `cdm`/`axion` host mass to match `no_sub` circular mean radial deflection within `< 1e-6"`), and `noise_redraw` (same noiseless `image_model` and exposure, reseeded `redraw` noise tail after passing `"Nominal noise replay mismatch"` check).
- **Phase 3 observational shifts (4):** `bkg_002`/`bkg_003` reuse the exact nominal noiseless `image_model` and replay `streams["observation"]` at `background_rms` = `0.02` / `0.03`; `psf_012`/`psf_016` re-render noiseless `image_model` at circular Gaussian PSF FWHM `0.12"` / `0.16"` (`truncation=3`) *before* Poisson and `0.01` background noise in `simple_sim()` order. Host mass and exposure remain fixed. While Gaussian background draws replay identically from `streams["observation"]`, the final `np.random.poisson(...)` step advances `MTRand` internally proportionally to local intensity rates.

### 4.2 Models, Zero-Retrain Inference, Saliency & Dual Uncertainty
- **Nominal training split (`train_1800`):** 1,800 nominal images (`600`/class, `SPLIT_SEED=20261213`, generation seeds `20261213..20261215`, excluded from eval streams, zero shared SHA-256 hashes with eval, portable ASCII-sorted manifest SHA-256 `88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`).
- **`cnn_medium_s4` (`seeds 0..4`):** Reuses Phase 2 final-epoch checkpoints (`epochs=25`, `dropout=0.0`, `early_stop_patience=0`) unchanged via `--checkpoints-dir`, verified via `0/12,600` legacy prediction mismatches and `6/6` checkpoint SHA-256 matches. Because all five seeds train on the same fixed `train_1800` split, between-seed variation estimates **conditional initialization/optimization variance** (`conditional_on: fixed evaluation dataset and fixed training set`), *not* training-data resampling variance (Bouthillier et al., 2021).
- **Radial-brightness baseline:** Closed-form ridge regression (`alpha=10.0`) over standardized 3-pixel circular annuli around `(74.5, 74.5)` (`36` bins), fitted exclusively on `train_1800` and reused unchanged (`19,800` total model predictions).
- **Saliency subset (`#426`):** `99` samples (`9` nominal) from groups `000`, `050`, and `099` across all `11` conditions exported strictly from `manifest.json`, independent of predictions.
- **Why both uncertainty intervals are kept separate:**
  1. **Test-sample group-bootstrap 95% CI (`Test CI95`):** Resamples whole source groups (`n=100`, `2,000` paired replicates, `bootstrap_seed=0`; Field & Welsh, 2007) holding the five trained CNNs fixed — answering *"how reliably does this trained ensemble rank conditions on new simulated source groups from the same population?"* Paired within-group differences $\Delta_g = a_{\text{shift},g} - a_{\text{nominal},g}$ cancel shared group difficulty.
  2. **5-seed Student-$t$ 95% interval (`Seed t-CI95`):** Computes $\bar{\Delta} \pm t_{0.975, \text{df}=4} \cdot s/\sqrt{5}$ ($t = 2.776445$) across seeds `0..4` holding the 3,300-image benchmark fixed — answering *"how sensitive is the degradation to stochastic optimization runs on this training split?"* Note: with `n=5`, `Seed t-CI95` spans zero whenever even one seed behaves oppositely (`psf_016` seed `3` `+2.67 pp`), even when `Test CI95` is strongly negative (`[-11.33, -5.53]`).

---

## 5. Results

### 5.1 Aggregate Metrics Across All 11 Conditions

| Condition | CNN Acc | Test CI95 (Acc) | Seed SD | Paired Δ (pp) | Test CI95 (Δ) | Seed $t$-CI95 (Δ) | Seeds Neg/Pos | Macro-F1 | Macro-AUC | Recall `[n, c, a]` | CNN Flip | Radial Acc (Δ pp) [Test CI95] |
|---|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---|---:|---|
| `nominal` | 0.7700 | [0.7413, 0.7973] | 0.0645 | +0.00 | [+0.00, +0.00] | [+0.00, +0.00] | — | 0.7626 | 0.9462 | `[0.832, 0.704, 0.774]` | 0.0000 | 0.7567 (+0.00) `[+0.00, +0.00]` |
| `noise_redraw` | 0.7713 | [0.7433, 0.8000] | 0.0871 | +0.13 | [-2.27, +2.67] | [-2.94, +3.21] | 3/2 | 0.7608 | 0.9353 | `[0.844, 0.682, 0.788]` | 0.1773 | 0.8000 (+4.33) `[+0.67, +8.33]` |
| `psf_012` | 0.7627 | [0.7340, 0.7907] | 0.0746 | -0.73 | [-2.60, +1.07] | [-4.06, +2.60] | 3/2 | 0.7574 | 0.9489 | `[0.844, 0.780, 0.664]` | 0.0987 | 0.7700 (+1.33) `[-0.67, +3.67]` |
| `psf_016` | 0.6847 | [0.6593, 0.7113] | 0.0934 | -8.53 | [-11.33, -5.53] | [-17.77, +0.71] | 4/1 | 0.6597 | 0.9369 | `[0.854, 0.832, 0.368]` | 0.2353 | 0.7533 (-0.33) `[-3.67, +2.67]` |
| `bkg_002` | 0.6080 | [0.5933, 0.6233] | 0.0667 | -16.20 | [-18.80, -13.53] | [-28.33, -4.07] | **5/0** | 0.5115 | 0.8571 | `[0.870, 0.036, 0.918]` | 0.4053 | 0.3333 (-42.33) `[-46.67, -37.67]` |
| `bkg_003` | 0.5680 | [0.5473, 0.5887] | 0.0399 | -20.20 | [-22.80, -17.53] | [-29.22, -11.18] | **5/0** | 0.5042 | 0.7751 | `[0.864, 0.120, 0.720]` | 0.4387 | 0.3333 (-42.33) `[-46.67, -37.67]` |
| `mass_0975` | 0.6960 | [0.6667, 0.7240] | 0.0673 | -7.40 | [-10.33, -4.67] | [-19.92, +5.12] | 4/1 | 0.6727 | 0.9093 | `[0.996, 0.468, 0.624]` | 0.2727 | 0.6767 (-8.00) `[-12.01, -4.00]` |
| `mass_1025` | 0.6007 | [0.5733, 0.6267] | 0.1079 | -16.93 | [-19.07, -14.80] | [-33.82, -0.05] | 4/1 | 0.5404 | 0.8811 | `[0.244, 0.686, 0.872]` | 0.3033 | 0.6800 (-7.67) `[-12.67, -3.00]` |
| `mass_105` | 0.4733 | [0.4513, 0.4940] | 0.0656 | -29.67 | [-32.13, -27.00] | [-42.00, -17.33] | **5/0** | 0.3679 | 0.8423 | `[0.000, 0.518, 0.902]` | 0.4487 | 0.5367 (-22.00) `[-27.34, -16.67]` |
| `mass_095` | 0.4080 | [0.3907, 0.4273] | 0.0619 | -36.20 | [-39.53, -32.73] | [-49.88, -22.52] | **5/0** | 0.3027 | 0.8515 | `[1.000, 0.132, 0.092]` | 0.5920 | 0.4767 (-28.00) `[-32.67, -23.00]` |
| `ring_matched` | 0.3460 | [0.3320, 0.3593] | 0.0144 | -42.40 | [-44.93, -39.73] | [-49.68, -35.12] | **5/0** | 0.2327 | 0.6136 | `[0.832, 0.178, 0.028]` | 0.5367 | 0.4200 (-33.67) `[-38.00, -28.99]` |

*(Precision note: Recalculating `metrics.json` under merged `#597` preserves accuracy, paired Δ, bootstrap CIs, seed intervals, `macro_f1`, `macro_auc`, `per_class_recall`, and confusion matrices bit-identically; raw `per_class_f1` changes by at most `4.94e-5`.)*

![Figure 1: CNN paired shift sensitivity showing separated group-bootstrap 95% CIs (n=100 groups, 5 CNNs fixed), 5-seed Student-t 95% CIs (df=4, fixed test and training sets), individual grey seed markers (0–4), and category-colored means (Panel A), alongside CNN 5-seed mean accuracy versus the training-only radial-brightness ridge baseline across all 11 conditions (Panel B).](figures/fig1_accuracy_and_deltas_all11.png)

### 5.2 Class-Specific Patterns & Instability

![Figure 2: CNN 5-seed mean per-class recall heatmap showing non-monotonic cdm collapse under bkg_002/003 and axion collapse under psf_016/ring_matched (Panel A), alongside prediction flip rates relative to the labeled 17.7% CNN noise-redraw control baseline and CNN macro-AUC annotations across shifted conditions (Panel B).](figures/fig2_per_class_recall_and_flips.png)

![Figure 3: Row-normalized confusion matrices with a shared class-recall colorbar across nominal, bkg_002, bkg_003, and psf_016. Top row pools 1,500 CNN predictions (five seeds evaluated on the same 300 images per condition; non-independent observations). Bottom row shows the single radial ridge baseline (300 predictions per condition), contrasting CNN class migration against 100% axion saturation of the radial baseline.](figures/fig3_observational_confusion_matrices.png)

1. **Background noise (`bkg_002`, `bkg_003`):** All 5 CNN seeds drop significantly (`-16.20 pp` and `-20.20 pp`), `macro_auc` falls steadily (`0.9462 -> 0.8571 -> 0.7751`), and predictions flip on `40.53%` and `43.87%` of images. Class recalls respond **non-monotonically**: at `0.02`, `cdm` recall plunges to `0.036` (`388/500` pooled `cdm` images classified as `axion`; seed `3` reaches `0.000`), while at `0.03`, `cdm` recall rebounds slightly to `0.120` as overall predictions drift toward `no_sub` (`46.2%` share). Meanwhile, the radial baseline exhibits **total 100% `axion` saturation** (`300/300` predictions, accuracy `0.3333`, `macro_f1=0.1667`, flip rate `0.6800`) at both noise levels.
2. **PSF broadening (`psf_012`, `psf_016`):** At `0.12"`, CNN mean accuracy (`76.27%`, `-0.73 pp`, `test CI [-2.60, +1.07]`) stays within sampling variability, with lower flip rate (`9.87%`) than independent `noise_redraw` (`17.73%`), though `axion` recall already drops (`0.774 -> 0.664`). At `0.16"`, aggregate CNN accuracy drops `-8.53 pp` (`test CI [-11.33, -5.53]`), with **`304/500` pooled `axion` predictions flipping to `cdm`** (`axion` recall `0.368`, seed `4` `0.110`), even while **seed `3` still gains `+2.67 pp`** (`axion` recall `0.670`; `seed t-CI [-17.77, +0.71]` spans zero) and `macro_auc` holds `0.9369`. Meanwhile, the radial baseline achieves `77.00%` (`+1.33 pp`) at `0.12"` and `75.33%` (`-0.33 pp`, `[-3.67, +2.67]`) at `0.16"`, exceeding the 5-seed CNN mean by `+6.87 pp`.

---

## 6. Scientific Interpretation: Mechanistic Evidence vs. Competing Explanations

### 6.1 Quantitative Mechanisms Verified Directly From Code, Images & Checkpoints
1. **Half-normal zero-clipped pedestal + outer-bin variance amplification explains 100% radial `axion` saturation (`MQ1`):**
   - *Pixel measurement on `benchmark_11cond`:* Because `simple_sim()` evaluates `expected.clip(min=0)` before Poisson sampling and normal zero crossings satisfy $\mathbb{P}(\varepsilon \le 0) = 0.5$ regardless of noise scale, `zero_frac` changes minimally (`0.443` nominal $\to$ `0.450` `bkg_002` $\to$ `0.457` `bkg_003`). Instead, positive half-normal noise grows linearly as $\mathbb{E}[\text{exposure}]\sigma_{\text{bkd}}/\sqrt{2\pi}$, raising outer-annulus (`r > 45 px`) pixel means from **`7.54`** (`nominal`) to **`15.03`** (`bkg_002`) and **`22.52`** (`bkg_003`).
   - *Refuting the "ring-excess resemblance" heuristic on `train_1800`:* Measuring `train_1800` inside the Einstein ring (`15 <= r <= 30 px`) shows **`axion` actually has *lower* mean ring brightness (`82.10`) than `no_sub` (`89.72`) and `cdm` (`84.64`)**, whereas in empty outer annuli (`r > 45 px`) finite-sample exposure/noise realizations left `axion` marginally higher (`7.60` vs `7.50` for `cdm`, `7.57` for `no_sub`).
   - *Linear-algebraic inspection of `radial_baseline.npz`:* Standardizing empty outer bins divides small counts by tiny training standard deviations (`std ~ 2.44–2.89` vs `82.45` at the ring), while ridge penalty `alpha=10.0` barely shrinks `z^T z` (`diag ~ 1800`). Consequently, summing standardized weights across bins yields a net **unit-shift logit slope** $\sum_b w_{b,c}/\sigma_b = [+0.1309, -0.6981, +0.5673]$ for `[no_sub, cdm, axion]`. Adding `+7.5 counts/px` shifts linear logits uniformly by `[+0.982, -5.236, +4.254]`, overriding nominal margins and saturating all `300/300` images into `axion`. Note: while this algebraic mechanism holds inside the saved ridge checkpoint, isolating the separate effects of zero-clipping vs. outer-bin standardization remains a subject for controlled counterfactual ablations.
2. **Pre-noise PSF peak attenuation & coarse-bin invariance:** Rendering `image_model` at `0.12"` and `0.16"` before Poisson sampling lowers noiseless peak ring brightness (`ring_ann`: `87.05 -> 86.35` on `no_sub`) while conserving finite-domain flux within `~3.5e-9`. Coarser 3-pixel annular bins largely average out Gaussian kernels of $\sigma \le 1.36$ px (`0.16"`), offering a consistent physical explanation for radial baseline stability under mild Gaussian blur.
3. **Distinguishing ranking discrimination, calibration, and classification accuracy on `psf_016` (`MQ2`):** On `psf_016`, threshold-free **ranking discrimination** stays high (`macro_auc = 0.9369` vs `0.9462` nominal), while **probabilistic calibration** worsens (`NLL`: `0.5198 -> 0.6943`; `Brier`: `0.3175 -> 0.4247`; `ECE(10)`: `0.0827 -> 0.1306`) and **hard classification accuracy / per-class recall** drop (`-8.53 pp`, `axion` recall `0.368`). Confirming the algebraic identity $\arg\max_k (z_k / T) = \arg\max_k z_k$ ($T > 0$), scalar temperature scaling leaves classification accuracy unchanged at **`0.6847`** across $T \in \{0.25, 0.5, 1.0, 2.0, 5.0\}$ and can only alter probabilistic calibration (`ECE`/`NLL`). Whether **class-specific decision-boundary adaptation** (such as logit-bias or prior-shift threshold adjustment) can recover `axion` recall without retraining—versus genuine high-frequency morphological information loss limiting recovery—remains an **untested hypothesis requiring controlled validation** on held-out shifted data.

### 6.2 Plausible Working Hypotheses *(Requiring Controlled Validation)*
1. **PSF-induced morphological information loss vs. decision-boundary drift:** Gaussian smoothing ($\sigma \approx 1.36$ px at `0.16"`) may damp fine high-spatial-frequency axion interference/vortex ripples into intermediate clump-like contrast, misaligning fixed training decision boundaries while leaving rank ordering intact—or inducing irreversible feature overlap at sub-resolution scales. Distinguishing reversible boundary drift from morphological information loss awaits controlled frequency ablations and `#426` attribution checks.
2. **`ring_matched` deflection collapse:** While `ring_matched` collapses CNN accuracy (`-42.40 pp`) by removing circular mean deflection differences, scaling `cdm`/`axion` host mass also changes host intensity gradients and inner arc width; attributing this strictly to circular radius vs. coupled contrast awaits `#426` spatial masking.

---

## 7. Methodological Rigor Comparison & Limitations

Compared against leading ML4SCI studies (e.g., Parul et al., 2025 *ApJ* on real HSC-SSP lenses; Alexander et al., 2023 *ApJ* on UDA + equivariant CNNs; Batra et al., 2026 on lensing-invariant self-supervision; Salunke et al., 2026 `AGENT_RELIABILITY.md`), this benchmark matches strong ML4SCI hygiene in **pairing controls, dual uncertainty separation, statistical verification, and reproducibility**—and improves upon typical single-seed benchmarks by uncovering `seed 3`'s divergent behavior and the exact ridge checkpoint mechanism. However, it remains a **single-architecture, single-split simulation diagnostic** rather than a multi-architecture or real-sky solution:

1. **Single simulated recipe:** Restricted to `Model I` with circular Gaussian PSFs (`truncation=3`), uncorrelated zero-clipped Gaussian sky noise, fixed exposure distribution, and no line-of-sight halos (`Dhanasingham et al., 2025`). Cannot predict real telescope robustness (`Taori et al., 2020`).
2. **Single architecture (`dropout=0.0`) & fixed training split:** Evaluates only `cnn_medium_s4` (`dropout=0.0`) and one ridge baseline trained on one 1,800-image nominal split (`train_1800`). Seed spread reflects initialization/batch variance conditional on that fixed split (`Bouthillier et al., 2021`).
3. **Poisson RNG coupling caveat:** Coupled `streams["observation"]` preserves exposure and normal random fields identically across conditions, while final `np.random.poisson(...)` draws consume rate-dependent `MTRand` steps internally.

---

## 8. Reproducibility & Future Questions

All scripts, pinned Python 3.10 simulator SHA-256 (`ef006070f99f57615601b9ff0bf87a659e8bc67b2b82ba7557b969019c4efc74`), canonical 1,800-image training digest (`88738158b813e36cb2699b7d1c0e1520a69aa75a4bde90146ec7319e96c80c35`), benchmark manifest (`a36f093244522606768c140f8afbae059ca3afda2a7d6573f5d2233a9b82befe`), `19,800` predictions, and `99` saliency IDs are preserved externally outside `docs/`, with deterministic recalculation verified under merged `#597`.

```sh
# 1. Generate 11-condition benchmark (pinned Python 3.10 Model I simulator env)
python scripts/gen_model1_distribution_shift.py /path/to/benchmark-11cond --groups 100 --include-observational

# 2. Evaluate reused Phase 2 checkpoints without retraining (Python 3.12 env)
uv run python scripts/eval_model1_distribution_shift.py /path/to/eval-11cond \
    --train-dir /path/to/nominal-train-1800 \
    --benchmark-dir /path/to/benchmark-11cond \
    --checkpoints-dir /path/to/phase2-eval/checkpoints

# 3. Deterministic metric recalculation
uv run python scripts/eval_model1_distribution_shift.py --recalculate-only /path/to/eval-11cond
```

Key open directions are **cross-architecture comparisons** ($E(2)$-equivariant CNNs, ResNets, ViTs/SSL backbones), **mechanistic `#426` saliency & frequency/clipping ablations**, and **evaluating untested class-wise boundary-adaptation vs. nuisance-aware training hypotheses under controlled held-out protocols**.

---

## References

1. Alexander, S., Gleyzer, S., McDonough, E., Toomey, M. W., & Usai, E. (2020). Deep learning the morphology of dark matter substructure. *ApJ* 893(1), 15. `arXiv:1909.07346`, `doi:10.3847/1538-4357/ab7925`.
2. Diaz Rivero, A., & Dvorkin, C. (2020). Direct detection of dark matter substructure in strong lens images with CNNs. *Phys. Rev. D* 101, 023515. `arXiv:1910.00015`, `doi:10.1103/PhysRevD.101.023515`.
3. Alexander, S., Gleyzer, S., Parul, H., Reddy, P., Tidball, M., & Toomey, M. W. (2023). Domain adaptation for simulation-based dark matter searches with strong gravitational lensing. *ApJ* 954(1), 28. `doi:10.3847/1538-4357/acdfc7` (`arXiv:2112.12121`).
4. Ćiprijanović, A., et al. (2022). DeepAdversaries: Examining the robustness of deep learning models for galaxy morphology classification. *MLST* 3, 035007. `arXiv:2112.14299`.
5. Filipp, A., Hezaveh, Y., & Perreault-Levasseur, L. (2025). Robustness of neural ratio and posterior estimators to distributional shifts for population-level dark matter analysis in strong gravitational lensing. *ApJ* 989(2), 226. `arXiv:2411.05905`, `doi:10.3847/1538-4357/adee20`.
6. Parul, H., Gleyzer, S., Reddy, P., & Toomey, M. W. (2025). Domain adaptation in application to gravitational lens finding. *ApJ*. `doi:10.3847/1538-4357/adee16` (`arXiv:2410.01203`).
7. Dhanasingham, B., Cyr-Racine, F.-Y., & Gilman, D. (2025). Neural posterior estimation of the line-of-sight and subhalo populations in galaxy-scale strong lensing systems. `arXiv:2511.17732`.
8. Sayed, H., Reddy, P., Toomey, M. W., & Gleyzer, S. (2025). FlowLensing: Simulating gravitational lensing with flow matching. *NeurIPS ML4PS*, `arXiv:2510.07878`.
9. Duplinskii, A., Reddy, P., Toomey, M. W., & Gleyzer, S. (2025). From simulation to survey: Benchmarking super-resolution for LSST-like lensing data. *NeurIPS ML4PS* (`openreview.net/pdf?id=uf6xLqnqn4`).
10. Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nat. Mach. Intell.* 2, 665–673. `arXiv:2004.07780`.
11. Taori, R., Dave, A., Shankar, V., Carlini, N., Recht, B., & Schmidt, L. (2020). Measuring robustness to natural distribution shifts in image classification. `arXiv:2007.00644`.
12. Bouthillier, X., et al. (2021). Accounting for variance in machine learning benchmarks. *Proc. MLSys*. `arXiv:2103.03098`.
13. Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *J. R. Statist. Soc. B* 69(3), 369–390. `doi:10.1111/j.1467-9868.2007.00593.x`.
14. Euclid Collaboration: McCracken, H. J., et al. (2026). Euclid Data Release 1 (DR1): VIS processing and data products. `arXiv:2611.15890`; STScI WFC3 Instrument Handbook Table 6.7.
15. Weiler, M., & Cesa, G. (2019). `arXiv:1911.08251`; Cheeramvelil, G. J., Gleyzer, S., & Toomey, M. W. (2023). *NeurIPS ML4PS*; Ojha, A., et al. (2024). *LensPINN*; Prasha, A. A., et al. (2025). `arXiv:2512.06642`; Batra, A., et al. (2026). *Lens-LeJEPA*.
16. Amol Salunke, A., Anand, M., Kumbam, P. R., Toomey, M. W., & Gleyzer, S. V. (2026). DLens: Closed-loop AI agents for parsimonious scientific ML in dark matter gravitational lensing. *Proc. AAAI Symp. Ser.* 10(1), 586–591. `doi:10.1609/aaaiss.v10i1.43459`.

---

## Appendix A — Per-Seed CNN Observational Breakdown (`seeds 0..4`)

| Condition | Seed | Acc | Δ (pp) | Macro-F1 | Macro-AUC | Recall `[no_sub, cdm, axion]` | Pred Share `[n, c, a]` | Flip Rate |
|---|---:|---:|---:|---:|---:|---|---|---:|
| `bkg_002` | 0 | 0.6433 | -19.33 | 0.5276 | 0.8915 | `[0.980, 0.010, 0.940]` | `[0.403, 0.003, 0.593]` | 0.2767 |
| `bkg_002` | 1 | 0.6400 | -3.00 | 0.5681 | 0.8603 | `[0.880, 0.090, 0.950]` | `[0.330, 0.047, 0.623]` | 0.5900 |
| `bkg_002` | 2 | 0.4933 | -30.00 | 0.4248 | 0.7416 | `[0.520, 0.050, 0.910]` | `[0.227, 0.030, 0.743]` | 0.4967 |
| `bkg_002` | 3 | 0.6067 | -14.00 | 0.4842 | 0.8923 | `[1.000, 0.000, 0.820]` | `[0.537, 0.000, 0.463]` | 0.2000 |
| `bkg_002` | 4 | 0.6567 | -14.67 | 0.5526 | 0.8998 | `[0.970, 0.030, 0.970]` | `[0.373, 0.017, 0.610]` | 0.4633 |
| `bkg_003` | 0 | 0.5767 | -26.00 | 0.5106 | 0.7925 | `[0.900, 0.100, 0.730]` | `[0.473, 0.087, 0.440]` | 0.3767 |
| `bkg_003` | 1 | 0.5733 | -9.67 | 0.5565 | 0.7467 | `[0.750, 0.260, 0.710]` | `[0.340, 0.227, 0.433]` | 0.5833 |
| `bkg_003` | 2 | 0.5133 | -28.00 | 0.4820 | 0.6690 | `[0.750, 0.200, 0.590]` | `[0.463, 0.110, 0.427]` | 0.4800 |
| `bkg_003` | 3 | 0.5533 | -19.33 | 0.4406 | 0.8366 | `[1.000, 0.000, 0.660]` | `[0.650, 0.000, 0.350]` | 0.2733 |
| `bkg_003` | 4 | 0.6233 | -18.00 | 0.5313 | 0.8307 | `[0.920, 0.040, 0.910]` | `[0.383, 0.040, 0.577]` | 0.4800 |
| `psf_012` | 0 | 0.8533 | +1.67 | 0.8511 | 0.9580 | `[1.000, 0.790, 0.770]` | `[0.367, 0.337, 0.297]` | 0.0833 |
| `psf_012` | 1 | 0.6467 | -2.33 | 0.6442 | 0.9415 | `[0.410, 0.970, 0.560]` | `[0.137, 0.667, 0.197]` | 0.1033 |
| `psf_012` | 2 | 0.7867 | -0.67 | 0.7825 | 0.9377 | `[0.980, 0.660, 0.720]` | `[0.413, 0.317, 0.270]` | 0.1133 |
| `psf_012` | 3 | 0.7667 | +2.00 | 0.7532 | 0.9493 | `[1.000, 0.500, 0.800]` | `[0.473, 0.200, 0.327]` | 0.0767 |
| `psf_012` | 4 | 0.7600 | -4.33 | 0.7560 | 0.9581 | `[0.830, 0.980, 0.470]` | `[0.277, 0.557, 0.167]` | 0.1167 |
| `psf_016` | 0 | 0.7767 | -6.00 | 0.7608 | 0.9482 | `[1.000, 0.900, 0.430]` | `[0.360, 0.487, 0.153]` | 0.2267 |
| `psf_016` | 1 | 0.5600 | -11.00 | 0.5305 | 0.9478 | `[0.480, 0.990, 0.210]` | `[0.163, 0.767, 0.070]` | 0.2433 |
| `psf_016` | 2 | 0.6833 | -11.00 | 0.6679 | 0.9013 | `[0.990, 0.640, 0.420]` | `[0.460, 0.397, 0.143]` | 0.2800 |
| `psf_016` | 3 | 0.7733 | +2.67 | 0.7676 | 0.9367 | `[1.000, 0.650, 0.670]` | `[0.453, 0.303, 0.243]` | 0.1767 |
| `psf_016` | 4 | 0.6300 | -17.33 | 0.5719 | 0.9505 | `[0.800, 0.980, 0.110]` | `[0.273, 0.690, 0.037]` | 0.2500 |
