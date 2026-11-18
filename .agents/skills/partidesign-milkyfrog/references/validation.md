# Validate saved PartiDesign designs

Use this reference for method/source/criteria choices, shared
ESMFold2-standard/AF3/Mol-1/Boltz-2 MSA policy, chemistry limits, result interpretation,
and reuse. Read the active checkout's
`docs/validate.md` for detailed flags, profiles, and custom metric rules; inspect
`configs/criteria.yaml` for exact preset thresholds. Paths here are relative to
the detected checkout, not this skill's installation directory. Use
[resource and budget choices](resources.md) for worker reservations and
prediction budgets.

## Establish the evaluation request

Validation takes existing **run or task directories** containing `result.csv`
and its saved CIF/PDB files, not a task YAML. Keep `resolved_config.yaml`, source
inputs, and result metadata available: chemistry, constraints, and planned
sample counts can depend on them. Several input paths and repeatable `--task`
selectors are supported.

Choose method, sequence sources, and passing criteria independently. Preserve
the user's choices; a predictor name does not define a sequence budget or a
quality threshold. Start with a plan matching those choices. For a bounded
original-sequence protein-binder example:

```bash
partidesign validate inference/first_run --task protein_fixture \
  --method esmfold2-fast --source gt:1 --criteria af3_basic --limit 2 --plan
```

`--plan` inspects inventory/config without loading models, searching databases,
or writing validation results. Inspect input errors and
`sequence_sources_by_sample`. It is not a full chemistry/backend compatibility
test. `--limit 2` caps result rows per task, including failed rows; it does not
promise two successful predictions. Use the requested scope rather than
silently adding a limit. Remove `--plan` for authorized execution after assets
and compatibility are checked.

## Select methods and assets

| Method | Use and main limits | Asset target |
| --- | --- | --- |
| `esmfold2-fast` | Protein/RNA/DNA and ligand-containing query-only refolding; check component/chemistry support | `esmfold2-fast` |
| `esmfold2-standard` | The same input modalities, with shared fixed protein-context MSA and no templates | `esmfold2-standard` |
| `af2_ig` | One standard-protein design chain with protein context; matched complex and isolated-chain predictions | `af2` |
| `mol1` | Multimodal prediction with shared context MSA/template cache | `mol1` |
| `mol1-constraint` | Complex prediction with optional protein-context SITE guidance; independent weights | `mol1-constraint` |
| `af3`, `af3-la` | Multimodal complex prediction with the selected MSA policy | Matching method name |
| `boltz2` (when available) | Standard protein context and one free designed ligand; complex prediction and native affinity | `boltz2` |
| `partiscore` | Interface scoring on original saved structures; no refolding/redesign | `download partiscore` |
| `vina_dock` | CPU chemical evaluation/docking of eligible refined pocket-ligand designs; runs alone | Environment Vina/Meeko/RDKit |

With no method/profile, runtime defaults to **`esmfold2-fast`**. A `--config`
profile can change this: `configs/validate.yaml` explicitly selects `af3`.
Repeated `--method` runs independent methods; `vina_dock` cannot be combined.
Explicit method/source/criteria flags replace the corresponding profile lists.

Prepare and check only required assets; e.g. `partidesign download
esmfold2-fast` then `partidesign check --model esmfold2-fast` when installation
is requested. Sequence-redesign download targets are `proteinmpnn`,
`solublempnn`, `ligandmpnn`, and `nampnn`; CyclicMPNN is Git-supplied. Downloads
do not prepare full MSA search databases. Respect the selected model root and
upstream model access terms. For structure directories lacking `result.csv`,
use standalone `partidesign score` for scoring as described in
[workflows.md](workflows.md), or pipeline with annotation.csv for sequence/structure
optimization as described in [partial-pipeline.md](partial-pipeline.md). Do not
invent result.csv rows as an input workaround.

## Optional Boltz-2 ligand validation

Check that the active CLI lists `boltz2`; read its `docs/validate.md` for the
Numba prerequisite. `download boltz2` prepares both checkpoints and the molecule
cache; `check --model boltz2 --load` strict-loads them on CPU. AF3 assets are not
required. Use `validate RUN --method boltz2 --source gt:1` for existing ligand
results with authoritative SMILES and standard protein context.

The initial route is one connected free designed ligand in complex mode.
Modified/cyclic/covalent inputs and ambiguous chemistry fail explicitly. The
original pose is the comparison reference, not a prediction template. Native
`boltz2_affinity_*` fields retain upstream units and do not use Vina thresholds.
No default Boltz screening threshold is supplied; ligand pairs have no ipSAE.

Defaults are one structure, three structure recycles and 200 steps; each
structure gets five affinity samples with 200 steps. Shared protein-context
MSA and exact template mappings use existing `auto/off/cache-only` controls;
designed proteins stay query-only. Keep native confidence, model-input evidence
and sequence state for resume/refilter/recompute. Recompute reuses saved
affinity values, not new predictions. Boltz-2 is also available in the explicit
ligand pipeline preset and coordinate-free screen. Vina standalone/default
validation behavior remains unchanged. Read [screen.md](screen.md) for CSV
candidates and the separate native-confidence representative/ranking policy.
Affinity internally re-samples; the scored-pose/crop evidence is retained and
is not the public confidence-stage CIF.

In a validation config, `boltz2: {steering: true, affinity: false}` enables native
physical/FK steering for ligand-containing complex prediction and skips affinity.
Defaults are `steering: false` and eligible `affinity: true`; inspect `--plan`.
Steering adds sampling work, leaves hotspot/pocket conditioning soft and does
not force contacts. It never applies to the separate affinity checkpoint.
Affinity values and binding probabilities share one switch; selecting only one
output does not save computation.

## Make the sequence budget explicit

`gt:1` means original generated identities, reported as branch `self`; it does
not mean experimental ground truth. Each MPNN draw redesigns identities on the
generated backbone before refolding.

| Source | Meaning |
| --- | --- |
| `gt:1` | One original-identity slot |
| `proteinmpnn:N`, `solublempnn:N` | Protein redesign with the named model |
| `ligandmpnn:N` | Protein redesign with molecular context |
| `cyclicmpnn:N` | Cyclic peptide redesign |
| `nampnn:N` | RNA/DNA redesign |
| Any MPNN name with `-fi:N` | Retain existing interface identities during that redesign |

Counts are positive integers. Original `gt:1` is always retained, including
when an explicit source list names only MPNN. Underscore aliases are accepted;
there is no public `auto` source spelling.

Without an explicit list, fold methods use original + one SolubleMPNN draw for
protein/peptide designs, original + one NA-MPNN draw for RNA/DNA designs, and
original only when no polymer design modality is resolved, including ligand-only
inputs. Standalone PartiScore and Vina use original only. A source list inside a
profile is explicit and replaces these defaults: `configs/validate.yaml` names
SolubleMPNN, so do not assume that profile will substitute NA-MPNN for RNA/DNA.

For example, `--source gt:1 --source proteinmpnn:2` requests three slots per
backbone. `--source gt:1` alone avoids extra redesign for a requested
original-only evaluation. Inspect the plan rather than inferring costs from
the number of generated structures.

The `-fi` suffix preserves identities at design residues whose heavy atoms lie
within 6 Å of selected molecular partners; it does not freeze coordinates.
Existing identity/motif constraints remain protected. Profiles may customize
the cutoff/partners. NA-MPNN uses polymer context and does **not** directly
encode small-molecule ligands. For ligand-binding RNA/DNA, `nampnn-fi` can retain
generated ligand-contacting identities, but does not make NA-MPNN ligand-aware.

## Choose and interpret passing criteria

Without criteria, ordinary validation collects metrics, leaves `success.csv`
without data rows, and publishes no passing candidates. Completion alone is
not a quality screen. Explicit `unfiltered_success: true` profiles report
completed evaluations without thresholds and cannot combine with named criteria.

Common starting presets, subject to input compatibility:

| Request | Preset |
| --- | --- |
| Protein binder with ESMFold2/AF3/Mol-1 | `af3_basic` or `af3_strict` |
| Linear/cyclic peptide binder with ESMFold2/AF3/Mol-1 | `af3_peptide` |
| Protein binder or eligible peptide with AF2 | `af2_ig_protein` or `af2_ig_peptide` |
| Protein or RNA/DNA monomer | `af3_protein_monomer` or `af3_na_monomer` |
| Joint protein–nucleic-acid geometry | `af3_protein_na_complex` |
| Protein or RNA/DNA binding a ligand | `af3_protein_bind_ligand` or `af3_na_bind_ligand` |
| Antibody with antigen context | `af3_antibody` |
| Atomic motif scaffolding | `af3_ame` |
| Refined ligand generation in a protein pocket | `odesign_denovo_ligand` |

`af3_peptide` requires `binder_iptm > 0.8`, `complex_design_rmsd < 2.5 Å`
and `rfd4_min_ipae_angstrom < 1.5 Å`,
without a binder pTM threshold. It applies to both linear and cyclic peptides.

Despite its name, `af3_basic` also supports both ESMFold2 variants and Mol-1. Read exact
rules before selecting a preset; missing required metrics are `unavailable`,
not a pass. Multiple `--criteria` are an **OR**: a row enters `success.csv` if
at least one screen passes. Conditions that must all hold belong in one preset.
For `any_prediction`, all its rules must hold in the same complete prediction.
`--presets FILE` replaces the preset catalog; follow the custom-rule examples
in `docs/validate.md` rather than inventing metric names or reductions.

Optional strict screens are `af3_ame_strict`, `af3_protein_bind_na_strict`,
`af3_na_bind_protein_strict`, `af3_protein_bind_ligand_strict`, and
`af3_na_bind_ligand_strict`. They include min iPAE: directional design–target PAE
minima are averaged per chain pair, then reduced to the minimum across eligible
pairs. Do not include design–design or context–context interfaces. The updated
`af3_alphaproteo` and `af3_antibody` also use this convention and target-aligned
binder partner-aligned geometry. Read the preset table in `docs/validate.md` for exact
thresholds and the reverse nucleic-acid extensions. Strict AME clash checks use
the refold, exclude directly bonded and truly coordinate-conditioned pairs,
and use distance <1.5 Å. Fixed residue identity alone is not a coordinate condition.
Legacy nonstrict ligand/NA/AME screens remain available. Older saved validation
requires `--recompute-metrics` for the new fields; refiltering does not create
missing evidence.

MPNN residue changes are supported in these partner-aligned metrics. Unchanged
residues use all observed reference atoms. Authorized changed protein positions
use N/CA/C/O and OXT present on both sides; changed RNA/DNA bases use sugar-phosphate atoms.
Do not discard the whole mutated residue or invent new sidechain coordinates.
Record selection and comparison counts in metric provenance. Same-sequence
comparisons remain all-atom. Fixed/motif/modified identities, context and
identity-dependent bond anchors must still match; missing required backbone
geometry is unavailable, while a normal permitted sequence change is not.
Normalize an unrequested ordinary terminal OXT absent from a predictor output;
retain explicit motif/chemical endpoint requirements.

Preserve metric units and alignment semantics: normalized confidence metrics
use [0, 1], RMSD/angstrom PAE use Å, and `ipae_normalized` differs from
`ipae_angstrom`. Joint-, self-, and partner-aligned RMSDs answer different
questions. PartiScore (`--score`) adds learned interface scores on original and
successful refolds, requires its weights, and does not replace criteria.

ESMFold2-fast/standard, AF3/AF3-LA, and Mol-1 also report `ipsae`,
`ipsae_design_to_context`, and `ipsae_context_to_design` in [0, 1], plus
`ipsae_pae_cutoff` (Å) and per-pair `ipsae_pairs`. The default profile setting is
`ipsae: {pae_cutoff: 10.0}`. Each directional score is the maximum over
design–context polymer pairs; `ipsae` is the maximum of the two directions.
Exclude design–design/context–context pairs. Protein and RNA/DNA, including
atomized residues with identifiable protein Cα or nucleic-acid C1′
representatives, are supported;
ligand/ion pairs are not applicable. Missing required PAE leaves scores
unavailable. AF2/PartiScore/Vina do not calculate ipSAE, and shipped filtering
and ranking remain unchanged.

## Antibody contact metrics

Preserve the native role, source-to-output and intended paratope mappings.
`antibody_interface_residues` counts unique antibody residues contacting antigen
through heavy atoms at ≤4 Å. `antibody_off_paratope_contact_fraction` is the
fraction outside `antibody.paratope`; omit VH–VL internal contacts. Omitted
paratope defaults to all CDRs and no framework independently of identity design
and soft template visibility. Missing mappings/context are unavailable evidence.

Standalone `antibody_contacts` is an optional screen with ≥7 interface residues
and ≤0.20 off-paratope fraction; `af3_antibody` and other existing standalone
defaults are unchanged. Multiple standalone criteria are OR, so combine contact,
confidence and geometry rules within one native preset when all are required.
Every antibody pipeline adds the contact rules on the same prediction even with
`criteria_mode: any`. The antibody pipeline profile uses ESMFold2-fast iteration,
Mol-1-constraint final with five samples of the selected sequence and native
`ranking_score` best selection before filtering,
RFD4 min iPAE and target-aligned binder RMSD each ≤3 Å during iteration and
≤2 Å at final validation.
Use native `presets.antibody_contacts` overrides for custom contact thresholds;
see `<repo>/docs/validate.md#antibody-contact-metrics`.

## Mol-1 and shared MSA policy

Use `partidesign download mol1` and `partidesign check --model mol1 --msa off`
for setup. The asset layout is `community_models/mol1/{source,checkpoint,common}`;
source is bundled, parameters and common resources are downloaded. External
model roots move checkpoint/common assets, not installed source. Check the
upstream parameter terms separately from the source-code license.

`--method mol1` uses the existing validation commands, sequence sources, criteria,
reports and resume behavior. Native profile settings belong under `mol1`:
`samples: 1`, `recycles: 20`, `steps: 200`, `seed: 101`, `dtype: bf16` by default.
It supports `mode: complex|monomer|both`. When explicitly selected for pipeline
final, Mol-1 retains five samples and filters the highest native ranking_score
prediction. Protein/nuc pipeline final uses ESMFold2-standard; antibody uses
Mol-1-constraint. An explicit `checkpoint` overrides the default checkpoint path. See docs/validate.md for
kernel and precision controls.

### Mol-1-constraint and epitope guidance

Use `download mol1-constraint`, `check --model mol1-constraint` and
`validate RUN --method mol1-constraint`. Native settings use `mol1_constraint`,
with the same sampling/kernel controls as `mol1` but only `mode: complex`.
Its default weight is `community_models/mol1/checkpoint/mol-1-constraint.pt`;
standard `mol1` keeps `mol-1-base.pt`. Source/common and the environment are
shared; do not download a second source tree or rehost upstream weights.

When this method is selected, every explicit protein-context hotspot becomes
native SITE conditioning, for all task modalities. Antibody `antigen.hotspot`
is the epitope. Preserve exact source chain/author residue/insertion-code
mapping through crops; never guess by sequence similarity, shifted numbering
or proximity. Missing, ambiguous, discarded or nonprotein sites are errors,
not permission to drop conditions. No hotspot means no SITE conditioning.

The partner is the union of designed chains, including Fab VH+VL. SITE guides
each declared context site toward any member of that union; it does not require
both chains or guarantee contacts. `antibody.paratope` remains the independent
contact-evaluation region; never turn its mask into forced contacts. Do not
invent public CONTACT/EXCLUSION controls.

Antibody defaults to fast iteration and constraint final5, fixed-antigen MSA
and templates off. Keep designed VHH/VH/VL query-only and preserve explicit
method/sample/template overrides. Other task defaults and standard Mol-1 stay
available. Screen maps explicit protein-context `pocket` sequence positions
to SITE. All three workflows use the existing resident backends and worker
CPU/GPU controls. Changed SITE inputs invalidate matching predictions, not
model residency. See `<repo>/docs/validate.md#mol-1-constraint-predictor-settings`.

Standalone repeated `--method` runs retain separate method reports/success
folders. Pipeline `final.methods` instead uses one shared candidate pool and
one union success directory; read partial-pipeline.md for that contract.

ESMFold2-standard, AF3/AF3-LA, both Mol-1 variants and Boltz-2 share `--msa auto`
and `--msa-source colabfold` defaults. AF3/AF3-LA, both Mol-1 variants and Boltz-2
also default to protein templates with maximum release date `2021-09-30`;
the antibody preset disables templates for its constraint final.
ESMFold2-standard consumes fixed protein-context MSA without
templates; Fast remains query-only even with shared `auto`. `esmfold2.msa`
accepts the same shared MSA schema, with model-specific YAML values overriding
shared YAML and common CLI options overriding both.

ESMFold2 native defaults are `msa_max_depth: 1024`,
`msa_column_mask_rate: 0.1`, and `msa_subsample_at_inference: true`. Depth is a
positive integer or `null`; `null` removes the row limit subject to native
feature caps. The mask rate must be finite and between 0 and 1; subsampling is
boolean. The existing prediction `confidence.msa` reports actual features and
effective depth after native selection and featurization, without new output
directories.

ColabFold searches fixed protein context and does not search nucleic acids.
`source: af3` also uses local databases for fixed RNA context in AF3/AF3-LA/Mol-1;
ESMFold2 keeps RNA/DNA query-only with either source. Structural templates are
protein-only and never consumed by ESMFold2. All designed GT/MPNN/VH/VL/VHH
chains remain query-only and are not automatically searched. `--msa off`
restores standard's historical query-only path and disables both MSA and
templates for AF3/Mol-1/Boltz-2. Generation and partial-reference coordinates do not
become prediction templates.

Use the same task selection as design/pipeline to prepare fixed-context inputs:

```bash
partidesign msa configs/examples/pipeline_tasks.yaml \
  --task protdbench_insulin_receptor --source colabfold --plan
```

Remove `--plan` for the authorized search. The command does not generate designs
or load prediction models. Its shared cache is
`<model_dir>/.cache/af3_msa/`, retaining source/profile/generation identity.
Different sources are not interchangeable. Pipeline `msa.csv` records which
entries its predictions used; do not duplicate the cache under every model/run.
A ready generation can be used by AF3, Mol-1 and Boltz-2. A compatible template-on
generation also supplies ESMFold2's template-off view while retaining templates
for the other consumers.

`auto` searches misses, `cache-only` requires ready entries without searching,
and `off` stays query-only. `--msa-profile` needs `cache-only`; independent
`partidesign msa --refresh` and prediction `--msa-refresh` create a new generation.
Changed standard prediction evidence requires `--rerun-refold` to preserve saved
sequence slots, or a full `--rerun` to regenerate them. A saved pipeline without
ESMFold2 MSA retains query-only standard on resume; use a new pipeline run to
enable MSA. The ColabFold route uses its service and HHsearch from
`colabfold-binaries`; the local
AF3 route needs its existing databases/HMMER tools. Public service requests are
serialized; never substitute another source after a failure. See `docs/msa.md`
for commands, endpoints, cache paths, date filtering and search resources.

GPU methods use visible CUDA devices. Fractional `--worker-gpus` reserves
scheduling capacity, not a memory cap. `worker_gpus`/`worker_cpus` in the
validation profile and their CLI flags apply globally across selected methods.
Methods run serially, with parallel workers within each method. Start with
model defaults and account for concurrent resident models, host RAM, effective
CPUs and additional MSA search CPUs before changing reservations. Standalone
GPU validation sizes its worker pool from GPU reservations and pending jobs;
raising CPUs per worker increases the requested CPU budget, not a worker-count
cap. Ensure the resulting total fits the process's CPU allowance.

## Check chemistry compatibility

- AF2 requires exactly one standard-protein design chain. It can evaluate a
  standard-residue head-to-tail cyclic design using cyclic offsets, but rejects
  modified design residues and unsupported crosslinks. Paired VH/VL cannot use
  that adapter.
- ESMFold2 input preparation retains resolvable fixed modifications and explicit
  cyclic, disulfide, cross-chain, and ligand bonds; backend component support
  still applies. Fixed modified identities must remain resolvable.
- AF3 retains supported modifications/ligand covalent links but omits explicit
  polymer–polymer links, including disulfides. Protein head-to-tail intent uses
  cyclic offsets. Refolding therefore does not independently verify every
  requested peptide crosslink; inspect generated/refined bond geometry too.
- Mol-1 uses native covalent-bond input for explicit terminal C–N, disulfide SG–SG
  and other supported links, with ESMFold2's bond endpoint rules. It keeps upstream
  positional encoding without an added cyclic-offset transform; `cyclic_offset`
  alone does not declare a closure bond. Explicit inter-residue links support single or
  unspecified bond orders. Input support does not guarantee final bond geometry.
- Antibody antigen metrics need antigen context. Preserve VH/VL/VHH and mutable
  CDR metadata; use the shipped antibody validation profile when appropriate.
- `vina_dock` needs a connected free designed ligand with authoritative SMILES,
  fixed protein receptor context, a usable source pocket ligand, task
  `postprocess: true`/`override: true`, and explicit successful OpenMM status.
  Failed refinement, covalent ligands, and nucleic-acid receptors are ineligible.
  It runs alone on CPU with original only, without `--score` or
  `--recompute-metrics`. The shipped criterion requires RDKit validity, docking
  success, QED > 0.25, and Vina < −8.18 kcal/mol. This evaluates generated pocket
  ligands; it is not the general fixed-identity docking workflow.

## Read reports and reuse work

Each task writes `validate/<method>/metrics.csv`, `success.csv`, `summary.json`,
`refolds/`, `success/`, logs, and `.state/`. Metrics have one row per sequence
slot. `success.csv` is the passing subset and may have multiple rows per
generated backbone; `input_file` identifies the original generated structure,
while prediction columns identify refolds. `success/` contains links.

Inspect `status`, `failure_stage`, `error`, and criterion status/reasons.
Distinguish unavailable/incompatible work from a completed threshold failure.
`summary.json` separates planned, completed, passing-sequence, and
passing-backbone counts; missing generation results are not silently removed
from the denominator. A limited trial is not a full-run success rate. Computational
passing does not establish experimental binding or activity.

| Requested operation | Reuse and effect |
| --- | --- |
| Repeat original command | Reuse sequences/complete predictions, finish incomplete work, rebuild reports |
| `--refilter` | Apply criteria to saved metrics; no models or new metrics |
| `--recompute-metrics` | Recalculate available metrics from saved structures/confidence; no new samples or PartiScore rerun |
| `--rerun-refold` | ESMFold2-standard/AF3/AF3-LA/Mol-1/Boltz-2: reuse all requested saved sequence slots and replace predictions; no missing MPNN generation |
| `--rerun` | Regenerate selected sequence/prediction slots from original design inputs |

Keep source order/settings consistent for resume; intentionally changed sequence
generation settings need a full rerun. Keep `refolds/` and `.state/` for reuse.
Refiltering needs the saved plan and per-sequence records in those directories;
`metrics.csv` alone is insufficient. Use the existing run/task directory as input.
Specify the intended method: each method has separate reports. Rerun flags
replace selected validation outputs, not original generated models.

Older completed results need explicit `--recompute-metrics` to add ipSAE.
Recompute keeps the saved cutoff (default 10.0 Å for older plans) unless the
`--config` profile explicitly supplies `ipsae: {pae_cutoff: ...}`. Without raw
PAE, only saved ipSAE with the same definition, chain-pair scope, and cutoff can
survive recomputation; absent evidence or a changed cutoff stays unavailable.
This operation does not create new predictions.

Refilter/recompute use the saved plan; `--limit` does not narrow it. Select tasks
explicitly. `--plan`, `--refilter`, and `--recompute-metrics` are mutually
exclusive. Refilter/recompute cannot accompany `--rerun` or `--score`;
`--rerun-refold` cannot accompany plan/refilter/recompute or full rerun.
`--msa-refresh` cannot accompany plan/refilter/recompute. Use `--refilter` for
new Vina thresholds or `--rerun` to dock again.

## Hand off passing results

Keep the saved named decisions, `.state/` plan, sequence records, and refold
files when handing eligible protein–protein complexes, including
antibody–antigen assemblies, or standard peptide–protein complexes to optional
[postfiltering](postfilter.md) with persistent Ray CPU actors.
Postfilter selects the union of actual complete predictions passing saved named
upstream criteria; a success link or CSV alone is insufficient. Use
`partidesign postfilter inference/RUN --plan` for metadata/tool checks before
requested execution. Scientific defaults and thresholds live in
`configs/postfilter_presets.yaml`; runtime resources/tools use
`configs/postfilter.yaml`. Complete samples resume together with their relaxed
CIFs, while older output formats require a fresh `--out`. Linear and physical
head-to-tail cyclic peptides are supported automatically, while nonstandard
residues, nucleic acids, and ligands remain unsupported. Upstream results are
preserved.

Independently, route passing original generated polymer backbones to clustering
in [workflows.md](workflows.md). Postfilter relaxed refolds do not replace
those clustering inputs. Start neither additional step unless requested.
