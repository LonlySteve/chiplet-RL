# FlexChip Phase 4 Layered-Shell And Interface Upgrade Plan

Last updated: 2026-04-10

## 1. Goal

Prepare the next simulation upgrade so that layout-level stress evaluation becomes more physically meaningful than the current:

- single-layer equivalent shell
- isotropic elastic patch model
- von-Mises-dominant risk proxy

The target is not full 3D high-fidelity modeling yet.  
The target is a **better global model** that still supports batch throughput.

## 2. Why Upgrade

The current built-in shell deck is useful for throughput, but it has clear limits:

- no true laminate representation
- no orthotropy
- no interface layer
- no cohesive/contact model
- no explicit interfacial output
- risk score mainly driven by shell stress proxies

This is enough for smoke/pilot ranking exploration, but not enough for:

- interface reliability claims
- delamination-oriented design screening
- high-confidence RL reward shaping

## 3. Upgrade Direction

The next round should move from:

- equivalent single shell section per coarse component class

to:

- layered shell substrate
- explicit package patch layers
- interface-aware post-processing metrics

## 4. Modeling Roadmap

### Stage 1: Layered substrate shell

Represent the flexible substrate as a laminate-style shell instead of a single isotropic shell.

Recommended minimal abstraction:

- PI base layer
- Cu trace-equivalent layer
- coverlay / adhesive-equivalent layer

Suggested implementation style:

- use composite shell sections or layered shell section definitions
- keep a global shell mesh for throughput
- map the whole board to one layered substrate definition first

What this buys us:

- more realistic bending stiffness
- better neutral-axis behavior
- more credible global deformation/stress distribution

### Stage 2: Component patch refinement

Keep components as shell patches at first, but make them less crude.

Recommended split:

- IC package patch
- connector/stiff stiffener patch
- passive patch

Refinements to introduce:

- distinct effective thickness
- distinct effective modulus
- optional local offset or stacking logic

The goal here is not perfect package fidelity.  
It is to avoid collapsing all top-side attachments into a single heuristic stiffness ranking.

### Stage 3: Interface-aware response extraction

Before introducing cohesive elements, first improve the **outputs**.

Add metrics such as:

- top-surface principal strain
- bottom-surface principal strain
- through-thickness bending-related stress proxy
- high-strain area ratio
- package-edge hot-spot metrics
- connector-root hot-spot metrics

If the substrate is layered, also try to extract:

- layer-wise stress/strain maxima
- layer-wise p95 values

These metrics are often more relevant than global von Mises alone for flexible electronics.

### Stage 4: Optional interface layer proxy

If batch cost allows, add a simple interface abstraction for selected regions:

- thin adhesive-equivalent shell layer
- or cohesive-style proxy only in local regions

Do not jump to full-board cohesive modeling first.  
That is likely too expensive and too fragile for early batch screening.

## 5. Recommended Metrics For The Next Round

The next response set should not rely only on:

- `sigma_vm_max_mpa`
- `sigma_vm_p95_mpa`
- `high_stress_area_ratio`

Add a second metric family:

### Global metrics

- substrate top-surface max principal strain
- substrate bottom-surface max principal strain
- p95 principal strain
- energy-density-style proxy if affordable

### Local/interface-oriented metrics

- IC-edge hot-spot max
- connector-root hot-spot max
- component-neighborhood p95
- top-k hot-spot mean
- area fraction above strain threshold

### Geometry-aware aggregation

For each layout, aggregate not only over loads, but also over regions:

- board-global
- IC-local
- connector-local

## 6. Solver And Mesh Recommendations

Keep the model batchable.

Recommended next-round choices:

- keep shell elements for the global model
- allow moderate local refinement near:
  - IC corners
  - connector roots
  - board boundary transitions
- keep `nlgeom=YES`
- keep stabilized static step available as fallback

Do not make the next round too ambitious all at once.  
A good next-step model is one that can run stably across dozens of layouts, not one beautiful model that only works for one board.

## 7. What To Change In Code

Likely touch points:

- [run_abaqus_batch.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/run_abaqus_batch.py)
  - add layered section generation
  - add material profile versioning for laminate stacks
  - add region-specific post-processing requests
- [postprocess_stress_results.py](C:/Users/钱成城/Desktop/1/fpc_preprocess/fpc_preprocess/postprocess_stress_results.py)
  - extract strain-oriented outputs
  - extract region-aware metrics
  - emit richer response summary fields
- [STRESS_SURROGATE_SCHEMA_AND_INTERFACE_SPEC.md](C:/Users/钱成城/Desktop/1/STRESS_SURROGATE_SCHEMA_AND_INTERFACE_SPEC.md)
  - extend target field definitions
  - define backward-compatible schema versioning

## 8. Recommended Next Experimental Design

Do not start with a huge batch.

Recommended validation ladder:

1. `3-5` layouts, `2-3` loads
   - only validate deck generation, solver stability, and metric extraction
2. `8-10` layouts, `4` loads
   - compare current Arm A vs layered-shell upgrade
3. repeated split surrogate evaluation
4. only then consider scaling to `30+` layouts

## 9. Success Criteria

The upgraded model is worth keeping only if it improves at least one of these without unacceptable runtime cost:

1. better layout-level truth score span
2. better surrogate Spearman vs truth
3. better repeated-split stability
4. more interpretable region/interface metrics
5. acceptable solver-failure rate

## 10. Practical Framing

This next round should be framed as:

- **physics upgrade for ranking quality**

not as:

- final certified reliability model

That framing keeps the work honest and helps us choose the right level of complexity.

## 11. One-Sentence Summary

The next useful step is not “finer mesh again,” but a **better shell physics abstraction plus better region/interface targets** so the surrogate can learn a more meaningful design signal.
