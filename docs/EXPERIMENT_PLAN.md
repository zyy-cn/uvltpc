# Experiment Plan

## Goal

Test whether language surface forms are a bottleneck and whether decoder-only LLM hidden states can induce a denser latent semantic field for unpaired alignment with DINOv2 visual modes.

## T1: verbal phrase anchors

Input: 20k clean positive visual phrases.

Feature: phrase-level Llama3 hidden mean or last-token pooling.

Hypothesis: T1 is interpretable but may be too sparse/discrete and may show hubness.

## T2: contextual hidden-state manifold

Input: same phrases, but encoded with multiple visual templates and multiple layers.

Templates should induce a visual-region reading, e.g. `A local image patch showing {text}.`

Compare layers: middle, late, final. Decoder-only final layer is not assumed optimal.

Hypothesis: some middle/late layers produce healthier semantic geometry than final-layer direct phrases.

## T3: anchored latent expansion

Generate latent semantic points around T2 anchors within component groups.

Supported methods:
- interpolation between neighboring anchors in the same group
- local PCA/Gaussian sampling around group anchors

Constraints:
- latent points stay anchored to verbal groups
- do not use free arbitrary learnable vectors in the first probe
- evaluate whether expansion improves coverage without hub/collapse

## Go/no-go criteria

Proceed to full method only if T2/T3 improves at least two of:
- lower hubness
- better target coverage
- higher intrinsic dimension stability
- lower NN distance after probe translator
- less collapse in mapped text cloud

If T3 improves marginal distribution but destroys neighborhood structure, reject latent expansion or add stronger constraints.
