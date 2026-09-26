# v2 release notes

This release replaces the earlier code excerpt with a reference implementation aligned to the current manuscript. See ALIGNMENT.md for precise scope.

## Breaking changes

- Targets are now CPU demand (MIPS), memory demand (MB), and instruction length (MI), in that order. Duration is used only by the optional offline simulator-target conversion, never as a predictor output.
- Output heads, positive activations, target scaling and checkpoint metadata changed.
- The legacy centralized and source-conditioned policies are replaced by one source-conditioned policy. Focal/KL soft distillation has been removed in favor of the manuscript's masked hard-label cross-entropy.
- Physical state dictionaries replace the ambiguous, pre-normalized nine-column matrix. Feature normalization is performed in one shared encoder.
- Teacher raw objectives, normalization, feasibility and rollout were rewritten. Old labels and Fitness_Array files are not accepted.
- Checkpoints have a glccf-paper-v2 format marker. Old checkpoints are rejected rather than partially loaded or silently randomized.

## Provenance and limits

SOURCE_MANIFEST.json records the hashes of the original files from which v1 was extracted; it is a provenance record, not a claim that v2 is identical to those files. No original project file was edited.

The v2 implementation is new work. Tests establish selected equation-level behavior and synthetic execution, not agreement with historical reported results. No real-data model retraining or simulator evaluation was carried out. Existing performance figures must not be represented as measurements of v2 without rerunning the actual experiments.

The current paper does not fully specify trace-to-MIPS/MB conversion, the exact local-observation transport, rollout release timing, optimizer settings, or model-deployment validation criteria. These interfaces/choices are explicitly documented rather than filled with hidden historical assumptions. Full Java integration and a validated automatic deployment loop remain outside this Python-only release.
