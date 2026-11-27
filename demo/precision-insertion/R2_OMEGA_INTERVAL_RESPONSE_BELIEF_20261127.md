# R2-omega: program-scaled interval response belief

Date: 2026-11-27
Status: fresh development/final synthetic evidence; R2 advances but is not passed

## Question

Can counterpart response become identifiable when it is defined as a causal
contact-interval state rather than a waypoint-local numerical-motion label?

The earlier 10 um rule was more than an order of magnitude below both the
0.5--5 mm program tolerances and the synthetic multi-view pose noise.  It
therefore labeled almost every small movable response as transfer and produced
opposite class-prior collapse on fresh seeds 167 and 199.

This experiment replaces that label with one task-name-free contract:

```text
program precision scale = minimum positive metre-valued predicate tolerance

no_transfer:
  accumulated counterpart displacement since contact onset <= scale

transfer:
  accumulated counterpart displacement since contact onset > scale
  and remains latched until contact release or counterpart change
```

The scale is a declared constraint-program scalar.  It is not a task, case,
stage, predicate or entity identifier.  Point and history models both receive
the same deployment-visible log scale.  The structured filter additionally
uses the causal state contract: every interval starts in no-transfer and the
latent transfer transition is absorbing until release.

## Support audit

Support is counted both by samples and by independent contiguous movable
contact intervals.  The trainability audit requires at least 10 intervals of
each response in training and five of each response in each evaluated split.
This is a minimum support gate, not a claim of statistical adequacy.

Seed-211 development support:

| Partition | no-transfer samples / episodes | transfer samples / episodes |
| --- | ---: | ---: |
| train | 155 / 35 | 24 / 14 |
| validation | 35 / 5 | 9 / 7 |
| test, unopened | 75 / 10 | 33 / 19 |

The seed-211 test partition was not used.  Validation selected the frozen
configuration in
`config/structured_interaction_belief_interval_seed211.json`.

Seed-229 final support:

| Partition | no-transfer samples / episodes | transfer samples / episodes |
| --- | ---: | ---: |
| train | 154 / 26 | 38 / 26 |
| validation, unused | 44 / 8 | 4 / 4 |
| test | 166 / 28 | 56 / 36 |

The final validation partition is below the five-episode transfer minimum and
was not used.  The independently selected seed-211 configuration was applied
directly to seed-229 test.  Training and test support pass their declared
minimums.

## Validation-only development result

On seed-211 validation, response contact-only macro-F1 is 54.08% for the point
model and 69.54% for causal history.  The selected structured filter reaches
65.55% end-to-end and 78.13% with oracle contact identity.  Transfer recall is
44.44% for history and structured belief, instead of collapsing to 0% or 100%
as in the preceding per-sample definition.

The validation-only transition configuration is:

```text
none stay / contact stay / release: 0.20 / 0.20 / 0.20
relative no-change probability:     0.55
no-transfer stay probability:       0.55
contact / factor emission power:    4.0 / 1.0
```

## Fresh seed-229 test result

### End-to-end contact association and factor macro-F1

| System | Contact identity | Phase F1 | Relative F1 | Response F1 |
| --- | ---: | ---: | ---: | ---: |
| point state | 89.82% | 49.97% | 41.16% | 49.71% |
| causal raw history | 87.84% | 46.08% | 40.88% | 51.09% |
| structured belief | **89.89%** | **75.58%** | **45.25%** | **73.08%** |

### Oracle-contact physical-factor diagnostic

| Factor | Structured F1 | Key recalls |
| --- | ---: | --- |
| phase | 87.75% | onset 95.00%, sustained 85.95% |
| relative motion | 53.78% | sticking 29.09%, sliding 81.59% |
| counterpart response | 82.87% | no-transfer 71.08%, static 100%, transfer 92.86% |

Both matched learned baselines have 0% transfer recall on final test.  The
structured filter retains 92.86% transfer recall while preserving 71.08%
no-transfer recall.  This is the first fresh final split in this program on
which the explicit response state does not collapse to one movable-response
prior.

## Reproducibility hashes

Development manifests and reports:

```text
observations: 337514949ff6fdd58b24d1d987ccb955b2ac8d8f8625b95a5fb915a49b1bd739
modes:        6e7630defb8879a104d7f6e9c6fedc5d43c409bd23c7bfd759fb9435b5358e87
baselines:    c5dddfe4bd70f6e85e2989969a69884e74a50d0b90d4859a10299babeaa14f8d
selection:    888c8918a7b1f95739e7702ed03bad01510b743b3315a6a200aaf47d37f96276
config:       b0874c2709b6be3339afa37fb01672ac30a188eb1546cd5c68bb856fd5409220
```

Final manifests, reports, models and samples:

```text
observations:      b27df134a07ba4e15935c29757c2a4f2d8f2856ab1b3f6e51599c1fd7003c0d9
modes:             a02d3ae8a5efbe0637d7434ab919aa90e54e165082e02ab88c9d0b26b53b2f72
baseline report:   aea07ff87306f5a86c5fbbb47eb586eb6af03d647cd8a446e1b1bd7276d9fefb
structured report: cdd9e5ad1bec6efb44e879046c51fe16da9a0e3f4b6ad48df5319b21ccd47979
point model:       fe10432353b1bfed8615ff3a64dbef1ab1400906f2333cf79462307d589bea9e
history model:     4c687538577b3f11ad904b95db5982c77214768fc5ffcdcb31d31f9d0c46fd5c
point samples:     9411c96c1437dab954e84d10baaa2c89bbef91c0fc2c47301a4cde328becaa28
history samples:   baa8e44ddb2c506fd1660993ca25aa7452d4f14e40ada3e2923ca91c58e6c9d0
structured samples:8a836d45be3f057edd8852b5c093924207c04189c83fe60877d253738de9c495
```

## Decision

The experiment supports the interval-latched, program-scaled response state
and rejects the old waypoint-local 10 um definition.  It also gives positive
fresh-split evidence that explicit physical transition structure can add value
over a matched raw-history network.

R2 is not passed.  Relative-motion sticking recall remains 29.09%, the corpus
uses synthetic dynamics/noise, the response result has one final seed, and no
synchronized cross-manifestation real history has been evaluated.  The next
valid step is not another label/window sweep on seed 229.  It is to improve the
relative-motion observation model on development data, then test the frozen
full belief on real histories before using it in R3 control.
