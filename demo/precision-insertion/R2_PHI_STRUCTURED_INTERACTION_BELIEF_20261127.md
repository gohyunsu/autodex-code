# R2-phi: explicit structured interaction belief

Date: 2026-11-27
Status: fresh joint-held-out synthetic diagnostic; R2 remains failed

## Question

Can an explicit, variable-support interaction belief preserve instantaneous
point-state evidence while using only physically valid temporal structure?

The diagnostic addresses the failure in `R2_UPSILON`: an unconstrained GRU
learned persistent sticking/transfer priors and did not transfer cleanly to
held-out graph compositions.  The new belief contains no task, case, stage,
predicate or entity identifier.  It uses:

- a variable-size contact-identity HMM;
- contact phase derived from the posterior transition joint;
- candidate-conditioned sticking/sliding substates that persist only while
  the same contact persists;
- candidate-conditioned no-transfer/transfer substates for movable
  counterparts; and
- exact compatibility: no contact implies not-applicable, fixed contact
  implies static response.

The learned point-state network supplies emissions.  The explicit filter adds
no learned parameter.

## Leakage contract

For each evaluation case, the code first materializes point-state emissions
and every structured posterior.  Only then does it open the privileged
interaction-mode sidecar.  Candidate movability is deployment-visible scene
metadata, not an entity-name heuristic.

The filter starts each precision-critical interval in separation.  At every
sample it computes

```text
q_t(c_prev, c) proportional to
    q_(t-1)(c_prev) A(c | c_prev) L_t(c)^beta
```

and obtains phase probabilities directly from this joint:

```text
separation = P(c_t = none)
onset      = sum P(c_(t-1) != c_t, c_t != none)
sustained  = sum P(c_(t-1) = c_t, c_t != none)
```

For relative motion and movable response, a same-contact transition propagates
the previous binary substate.  A new contact resets that substate to an
uninformative prior before multiplying the current point emission.  This is a
factored approximation, not a task-specific state machine.

## Development-only selection

A new seed-113 corpus was used for development:

```text
train / validation / generated-unread test: 48 / 12 / 12 cases
point model: seed 17, hidden 32, 80 epochs, Adam 1e-3
selection partition: validation only
```

An initial narrow persistence grid was visibly over-regularized on this same
development validation set.  It was replaced by the final declared 135-point
grid containing weak contact persistence and point-emission powers 1, 2 and 4.
This is development-set iteration, not independent evidence.  The selected
objective was declared as the mean of:

1. contact-only contact-identity accuracy;
2. contact-only phase macro-F1;
3. contact-only relative-motion macro-F1; and
4. contact-only response macro-F1.

The selected configuration is frozen in
`config/structured_interaction_belief_seed113.json`:

```text
none stay / contact stay / release: 0.40 / 0.40 / 0.20
relative / response stay:           0.55 / 0.55
contact / factor emission power:    4.0 / 1.0
```

Development validation objective:

| System | Contact | Phase F1 | Relative F1 | Response F1 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| point state | 76.29% | 74.85% | 58.28% | 64.39% | 68.45% |
| structured belief | 70.10% | 82.69% | 60.78% | 69.66% | **70.81%** |

Development artifact hashes:

```text
physics manifest:
  f7afefa4ef16144f1c3aa23e09e9465a0738eb2262ebe2bec6dc9f41cfa0053a
observation manifest:
  7fd0db8aa585b8ea3a3630cde41a9ddd3077c244e53f64c5023c4a70c5e9e879
interaction-mode manifest:
  1a81e88ac870549b6ca24e7ddfae2fd5fdd5a566d4f22d6fb5716e715064a6f1
point model:
  ff3f6d271f072fdb53e379671a6c734ab57533438b28be43c8680adc92aa8a94
selected config (generated copy):
  e3da523a36b1393cba967b0456f19e07f5bb2fe4e58d37ded85a48da948f5681
selection report:
  82d0cb46aea9e13bf8d3d7ed4d132c268aca5bae1d4828a264ab879119ae44f8
```

## Fresh final protocol

The configuration above was frozen before generating seed 131:

```text
train / validation / joint-held-out test: 48 / 12 / 24 cases
point and raw-history models: same seed 17, hidden 32, 80 epochs, Adam 1e-3
structured filter: frozen seed-113 JSON; no final-seed tuning
```

Final artifact hashes:

```text
physics manifest:
  8e6d5a3afad40bde62ecacf5c101a733b65e6cf8121a41c328707c678ad5c9ea
observation manifest:
  c8502a6f60d7621b58fce07e0a24deb0484e7dcc0b0ad4643324bfbda40d8dab
interaction-mode manifest:
  5109df27cc14c5f88ff2ca1f62e4ba632fc02dc4583939d1d0cdb8bcf2bc325d
point model:
  5bb253ff9f446f920dc9e2330a459adc2ffad9918866a20150f008fdf18e6037
raw-history model:
  280bc36dd9b84e6b460df7414ec30fcef3adf42857301ab37f5d672cdf74c644
point / history / structured test sample files:
  b3e10dba317a20467685db37275ff1cd152506849438c20febcc1794c3dc730c
  739f22d17af80bc8cf93a01877eea37b29537e83fc3fb232c15babf66805cf8f
  6f16de89080706551e877a65fc5e5ac3fa683296d94b2c72bf31a531256427e2
```

The final baseline and structured runs were repeated after report export was
changed to separate validation from test.  Both model hashes and all three
sample hashes were bit-identical to the first run.

## Test-only results

### End-to-end association and factors

The primary score uses predicted, not oracle, contact identity.

| System | Contact identity | Phase macro-F1 | Relative macro-F1 | Response macro-F1 | Declared mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| point state | **79.74%** | 48.85% | 11.77% | **58.09%** | 49.61% |
| raw history | 68.06% | 44.11% | **40.27%** | 52.10% | 51.13% |
| structured belief | 72.91% | **69.52%** | 11.14% | 56.37% | **52.48%** |

The structured belief wins the predeclared average, but the margin is small and
does not imply that all interaction factors are identified.

### Oracle-contact factor diagnostic

This diagnostic selects an already-materialized candidate output using the
true contact only after prediction.  It isolates factor estimation from
association.

| Factor | Support | Point F1 / acc. | History F1 / acc. | Structured F1 / acc. |
| --- | ---: | ---: | ---: | ---: |
| phase | onset 141, sustained 313 | 51.87 / 72.47% | 51.87 / 72.47% | **89.03 / 90.09%** |
| relative | sticking 55, sliding 399 | 15.01 / 15.64% | **57.48 / 64.32%** | 15.01 / 15.64% |
| response | static 210, no-transfer 23, transfer 221 | 65.02 / 94.93% | 65.02 / 94.93% | 65.02 / 94.93% |

Per-class recall explains the result:

```text
structured phase: onset 95.04%, sustained 87.86%
point/history phase: onset 11.35%, sustained 100.00%

point/structured relative: sticking 100.00%, sliding 4.01%
history relative:          sticking 100.00%, sliding 59.40%

all response models: static 100.00%, no-transfer 0.00%, transfer 100.00%
```

## Decision

The phase hypothesis passes this synthetic split: phase should be represented
as a transition over contact identity, not as an unconstrained semantic head.
The complete interaction-belief hypothesis does not pass.  The point emission
for relative motion does not transfer to the final graph compositions, and no
model identifies no-transfer.  A post-test hybrid that selects structured
phase, history relative motion and another response estimator is explicitly
rejected.

R2 therefore remains failed.  The next experiment must change the observation
contract, not tune this test:

1. expose physically meaningful finite-difference relative translation and
   rotation between payload and each candidate counterpart;
2. expose candidate displacement history for movable-response estimation;
3. retain the validated transition-derived phase factor unchanged; and
4. evaluate the revised emissions on another new development/final seed pair
   before introducing a controller.

Real synchronized cross-manifestation observations, calibrated noise and
validated mesh-family worlds are still missing.  This synthetic result cannot
support a real-robot or RSS generalization claim.
