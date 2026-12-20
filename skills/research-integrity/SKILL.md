---
name: research-integrity
description: Preserve valid evidence, claim discipline, and versioned publication for Loop or Drop and SurgeryBench work.
---

# Research Integrity

Use this skill before reading for analysis, modifying, generating, or publishing any research
result, manuscript, figure, table, `results.md`, ledger, or outreach material in this repository.
It applies to the original Loop or Drop study, the v3 fairness study, and all SurgeryBench
experiments.

## Core rule

Evidence is immutable. Never overwrite, delete, relabel, silently replace, or selectively omit a
run, config, log, figure, result, failed attempt, or aborted attempt. Keep active runs in `runs/`;
keep superseded runs in `runs_superseded/` with a written reason. New analysis must be additive and
reproducible from preserved inputs.

## Work-state labels

Use these labels precisely in code, reports, release notes, and conversation:

- **Designed:** protocol or plan exists; no outcome-producing work has occurred.
- **Prepared:** configs and execution manifest exist; no outcome-producing work has occurred.
- **Executed:** runs finished or stopped, with every outcome retained.
- **Analyzed:** frozen scripts generated the stated statistics from the retained inputs.
- **Technically verified:** code paths, tests, and claimed artifacts were independently checked.
- **Published:** a versioned public record has been verified after release.

Do not use a later label when an earlier one is the only demonstrated state.

## Before analysis

1. Identify the governing preregistration or protocol and its immutable DOI/version, if any.
2. Create a run inventory covering every planned arm, seed, and expected artifact.
3. Record missing, failed, interrupted, duplicated, or superseded runs and their disposition.
4. Compare the completed config and source revision against the protocol. Treat every mismatch as
   a deviation, not as an invisible implementation detail.
5. Keep exploratory work separate. It may be reported, but it cannot be presented as a
   preregistered primary outcome.
6. Do not alter hyperparameters, block selection, metrics, tolerances, exclusions, or analysis
   rules after inspecting outcomes. If a change is necessary, record it in `DEVIATIONS.md` before
   rerunning and label the resulting analysis exploratory.

## Fair-comparison standard

For a claim about looping versus dropping, compare the loop arm directly to the drop-only control
with the same base model, dataset/split, seed set, training budget, evaluation procedure, and
defined layer-selection rule. Keep both parameter and effective-depth/compute accounting visible.
Never infer a loop-specific benefit from a baseline-only comparison.

For inference-latency evidence, hold fixed the hardware, operating system, model format, precision,
runtime/engine, prompt-length grid, generated-token count, batch size, warm-up procedure, sampling
settings, repetitions, and timing definition. Report all measurements, including variation. A new
runtime is a separate engineering intervention and cannot support an architecture-only claim unless
all compared variants use it equally.

## Analysis and claims

1. Generate numbers and figures from scripts; never hand-type research numbers into a manuscript.
2. Use paired analysis for paired seeds or per-item/per-block outcomes. Report raw values,
   denominators, effect direction, uncertainty intervals, and the precise estimator.
3. Preserve and disclose baseline instability, numerical nondeterminism, crashes, timeouts, and
   infrastructure failures. Do not count those as successful detections or favorable outcomes.
4. Distinguish statistical support, practical significance, and external validity. A small effect
   is not automatically useful, and one model/dataset does not establish generality.
5. State negative, null, and boundary-condition results as plainly as positive results.
6. For SurgeryBench, a plan or execution manifest does not demonstrate a latency target; only a
   completed, controlled benchmark can do that.

## Release gate

Before a paper update or Zenodo release, verify all of the following:

- The run inventory is complete or every omission is explicitly documented.
- The protocol comparison and all deviations are documented.
- Tests pass from the documented environment.
- Analysis scripts regenerate tables and figures from preserved inputs.
- The manuscript distinguishes confirmatory and exploratory evidence.
- Limitations, compute accounting, licenses, data/model terms, and conflicts are accurate.
- The release package includes source revision, configs, manifests, result inputs or permitted
  references, generated outputs, reproduction commands, and a version description.
- No confidential information, secrets, restricted data, or employer material is included.
- The employment/IP and publication-review obligations have been reviewed where applicable.

If any gate is unmet, stop before publication and report the exact unmet condition.

## Zenodo versioning

Use a new Zenodo version for a corrected or expanded record. Never replace a published archive.
Before publishing, inspect the title, creators, ORCID, description, license, keywords, related
identifiers, files, checksums, and version description. After publication, verify that the public
record opens, files are present, metadata is accurate, and the new DOI/version is linked correctly.
Record the verified publication status in the repository release notes without implying peer review
or external validation.

## Prohibited shortcuts

- No cherry-picking favorable seeds, tasks, blocks, prompt lengths, or latency measurements.
- No post-hoc threshold, tolerance, or metric substitution presented as preregistered.
- No deleting failed or inconvenient evidence.
- No describing controlled or product-MVP runs as independent replication.
- No publication before release-gate verification.
