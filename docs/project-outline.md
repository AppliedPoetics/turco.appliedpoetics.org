# Form model: project outline

Dec 26, 2026 · @Douglas Luman

A discriminative model reads a poem and answers typed multiple-choice questions about its form with calibrated probabilities, and a loop around it proposes hybrid and nonce forms as specifications. It never writes poems. This outline is for handoff to a build agent and replaces the earlier JEPA-based plan; related notes are the [dataset survey](https://claude.ai/artifact/5LGJgrsCcyuaFgEH2yAcL3) and the [note on subjective questions](https://claude.ai/artifact/SU659TaZrsGBaYeHhnCUX3).

## Goal and scope

The project builds a structural reader for poetry, aimed at working poets, that answers questions about form with probabilities it can back up.

**In scope**

- A discriminative model with a Jev-style interface: a poem plus typed questions in, probability distributions out.
- Zero-shot answers about categories the user supplies at inference time, including custom forms and user-defined subjective criteria.
- A synthetic-first training pipeline whose labels come from a symbolic analyzer.
- A proposer loop that invents hybrid and nonce forms as specifications and checks them with the model.

**Out of scope**

- Generating poems or lines of any kind.
- Training on subjective labels. Users define subjective criteria in the question text.
- A JEPA-style latent planner and a generation adapter, both dropped from the earlier plan.

**Deferred**

- Languages beyond English, audio alignment, and a model-size scaling study.

## Model interface

The model takes a poem and one or more typed questions, answers every question in parallel, and returns one probability distribution per question.

| Type | Options | Example question | Output |
| --- | --- | --- | --- |
| noul (true/false) | true, false | Does line 9 scan as iambic pentameter? | P(true), P(false) |
| choice | An unordered list, each option described in criteria text | Which of these rhyme schemes does the poem use? | Distribution over the options |
| score | An ordered list, anchored in text | How regular is the meter? | Distribution over the ordered levels |

- Criteria can be a rule written as a spec, a handful of example poems, or a loose description. Questions may refer to line numbers.
- Questions cannot depend on each other’s answers. A dependent question takes a second request.
- The model returns distributions only. The mode, a confidence value, and a probability-weighted score are computed by fixed formulas outside the model.
- The poem is plain text with stanza breaks. A phonetic side channel is added at input time (see Training plan).

## Data and labels

Every objective label comes from the analyzer, so the sources below supply pronunciations, real poems, and gold checks, not human annotation.

| Source | Role | Notes |
| --- | --- | --- |
| [CMUdict](https://github.com/cmusphinx/cmudict) | English pronunciation and stress for the analyzer and the input side channel | Research and commercial use unrestricted; acknowledge the origin |
| [Prosodic](https://pypi.org/project/prosodic/) | Scansion component of the analyzer | License unconfirmed |
| [PoeTree](https://zenodo.org/records/17414036), English portion first | Real poems with poem structure | CC BY-SA 4.0; some other-language portions are CC BY-NC-SA 4.0 |
| [Haider metrical corpora](https://arxiv.org/abs/2102.08858) | Gold meter labels | About 7,000 hand-annotated lines; English part is 64 poems, 1,212 lines |
| [Chicago Rhyming Poetry Corpus](https://github.com/sravanareddy/rhymedata) | Gold rhyme schemes | Public domain; English and French |
| [Gutenberg Poetry Corpus](https://huggingface.co/datasets/biglam/gutenberg-poetry-corpus) | Word frequencies for the filler vocabulary | CC0; line-level only |
| An open-weights LLM | Constrained drafts for one realizer | Licenses vary; check terms on using outputs for training |
| Hand-collected exemplars of rarer forms | Held-out zero-shot test | Villanelle, pantoum, ghazal; to be collected |

The [dataset survey](https://claude.ai/artifact/5LGJgrsCcyuaFgEH2yAcL3) has sizes, other languages, and licensing detail. Share-alike terms mean derived releases carry the same license, and NC portions rule out commercial use.

## Training plan

Training is synthetic first: a generator samples form specs, realizes poems, and writes questions whose answers the analyzer computes exactly.

**Generating triples**

1. Sample a spec from the form grammar, either a known form or a random composition of its parts.
2. Realize an instance with one of three realizers, mixed so the model cannot key on one generator’s quirks: templated filler (dictionary words that satisfy stress and rhyme), analyzer-verified drafts from an open-weights LLM, and real poems labeled by the analyzer.
3. Make near-misses by breaking exactly one constraint (swap an end word, drop a syllable, skip a refrain). These are the hard negatives, and their labels are exact by construction.
4. Render questions in the three types. Paraphrase the criteria, vary the option wording, and shuffle the option order.
5. Set the target to the analyzer’s answer as a soft distribution. Where the analyzer has alternative parses, use their weights instead of a one-hot label.

**Model and input**

- Input is the question and options, then the poem, with a phonetic side channel. Start by serializing phonemes and stress inline after each word, and move to per-token feature embeddings later.
- Backbone is a pretrained small encoder. Read a hidden state at each option’s marker token, map it to one logit, and take a softmax over the options. This handles any number of options in one pass.
- Size is about 20-30M parameters on CPU or about 150M on a GPU. Rough cost is 6 × parameters × tokens FLOPs: a 22M model on 200k examples of 256 tokens is about 7e15 FLOPs, roughly 19 hours at 100 GFLOPS.

**Loss**

```python
import torch, torch.nn.functional as F

def loss_fn(logits, target, mask, is_ordinal, w_brier=0.5, w_emd=0.5):
    # [B, K] over padded options; target sums to 1 over valid options
    logits = logits.masked_fill(~mask, -1e9)
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    kl = (target * (target.clamp_min(1e-9).log() - logp)).sum(-1)
    brier = ((p - target) ** 2).sum(-1)
    emd = (p.cumsum(-1) - target.cumsum(-1)).abs().sum(-1) * is_ordinal
    return (kl + w_brier * brier + w_emd * emd).mean()
```

KL against soft targets is the main term, the Brier term pushes toward calibration, and the earth-mover term makes ordered scales penalize far misses more than near ones. After training, fit a temperature per question type on held-out data.

**Curriculum**

- **Stage A, primitives:** syllable counts, stress, end rhyme, repetition. This teaches the phonetic side channel.
- **Stage B, composition:** full specs from the grammar in the criteria text, plus example-based criteria, graded structural scales, and loosely phrased criteria. Hold out entire known forms and specific operator combinations.
- **Stage C, real poems:** real poems with analyzer labels and soft ambiguity.

There is no stage with human subjective labels. Users define subjective criteria at inference time.

## Evaluation

The model is judged on both accuracy and calibration, reported separately for each question type.

- **Metrics:** accuracy, Brier score, expected calibration error, and reliability curves.
- **Held-out forms:** train with villanelles, ghazals, and pantoums removed, and measure zero-shot accuracy and calibration on them.
- **Held-out operator combinations:** hold back specific combinations of grammar parts to test compositional generalization.
- **Real-poem gold sets:** the Haider and Chicago labels, plus PoeTree poems labeled by the analyzer.
- **Baselines:** the analyzer alone, a general LLM given the same questions, and Jev itself if early access is available.
- **Generator-artifact probe:** train a classifier to tell which realizer produced a poem. It should score near chance, or the model can shortcut.
- **Synthetic-to-real shift:** fit the per-type temperature on held-out real poems and compare calibration before and after.
- **User-defined criteria:** there is no ground truth. Have a few poets define criteria and judge the answers, and let each user calibrate with 15-20 of their own labeled poems.

## Proposer loop

The model never writes poems, so proposing a new form means generating a form specification and using the model to judge it.

A grammar of form parts defines the space: stanza length, rhyme scheme, refrain rules, repetition rules (such as line 2 returning as line 1 of the next stanza), meter or syllable counts per line, and closing rules. Known forms are points in this space, and hybrids and nonce forms are other points.

1. **Propose specs.** Mutate and cross the specs of known forms, or search the grammar directly. Specs drafted by an LLM in the criteria language are an option, and still not poem generation.
2. **Check feasibility symbolically.** A constraint solver with a pronunciation dictionary confirms that a poem satisfying the spec can exist. Contradictory combinations are removed here.
3. **Instantiate skeletons.** A rule-based realizer produces stress-and-rhyme skeletons or placeholder-word instances, never finished poems.
4. **Score with the model.** Ask which known forms an instance resembles (parent mix), whether instances can be told from near-misses when the spec is the criteria (detectability), and how regular the pattern is.
5. **Rank for diversity.** Keep a spread of different candidates using novelty search, not ten variants of one idea.
6. **A poet reviews the shortlist.**

Parent mix is defined structurally as the share of constraints a candidate inherits from each parent form. It is a definition and not ground truth, so poets can disagree with it in review.

The shortlist record might look like this, with invented values to show the format only:

```
CANDIDATE   "Chained ghazal"
SPEC        couplets; line 2 of each couplet ends in a refrain;
            line 2 returns as line 1 of the next couplet;
            final couplet closes on the poem's first line
FEASIBLE    yes
PARENT MIX  ghazal 0.46 | pantoum 0.41 | other 0.13
SELF-TEST   instances recognized 0.93 | near-misses rejected 0.88
```

## Build order

Build the analyzer first, because every label, baseline, and generator check depends on it. Each milestone has a gate before the next begins.

| Milestone | Deliverable | Gate |
| --- | --- | --- |
| M0 Analyzer | CMUdict, Prosodic, and a rhyme detector producing a form record per poem; a log of disagreements with human labels | Agreement with the Haider and Chicago labels is measured and reported |
| M1 Grammar and realizers | Form spec language, templated realizer, near-miss generator | The analyzer confirms every positive instance and flags every near-miss |
| M2 Question generator and baselines | Question templates in the three types, with paraphrase and option shuffling; baseline results from the analyzer alone and a general LLM | A hand-checked sample shows the generated labels match the analyzer |
| M3 First model | Small CPU training run with the loss above and per-type temperature scaling | Accuracy, Brier score, and calibration error reported on held-out forms and operator combinations |
| M4 Real poems | Stage C training on PoeTree English; temperature fit on held-out real poems | Results reported on the Haider and Chicago gold sets |
| M5 Proposer loop | Feasibility check, scoring, diversity ranking, shortlist format | A shortlist poets can review |
| M6 Lexical constraint solver | Joint syllable/stress, rhyme, and repetition solving with witnesses, conflicts, and bounded-search certificates | Every feasible witness validates independently; every infeasible result has a reproducible proof; no resource-exhausted result is called infeasible |
| M7 Interface | Diagnostic output and per-user calibration for user-defined criteria | A small group of poets tries it |

After M7: other languages (DLK for German meter is the first candidate), audio alignment, and a model-size scaling study.

## Open decisions and risks

Six decisions are still open, and the biggest risks come from training on analyzer labels and trusting probabilities that nothing validates.

**Open decisions**

- Whether the proposer starts as a hand-built grammar search or with LLM-drafted specs.
- Whether the work will be released commercially, which decides whether CC BY-NC-SA portions of PoeTree can be used.
- The backbone model and size.
- Whether the phonetic side channel is inline text or per-token feature embeddings.
- English only, or German as well through DLK.
- Whether to pursue a base-model release and a scaling study after M7.

**Risks**

- **Oracle errors become labels.** The analyzer’s mistakes on stress ambiguity are baked into training data, so M0’s disagreement log matters.
- **Synthetic-to-real calibration shift.** Confidence learned on generated poems may not transfer to real ones.
- **Generator artifacts.** If the model can tell which realizer made a poem, it can shortcut.
- **Unvalidated probabilities on user-defined criteria.** A confident number on a vague criterion looks authoritative and has no ground truth behind it.
- **Coherence is not merit.** The model scores whether a form is coherent and detectable, not whether it is good, and searching against it can find forms it likes for the wrong reasons. Keep poets in the loop.
- **Share-alike and legal status.** Whether trained weights count as derivatives under share-alike terms is unsettled, and legal advice is needed before releasing weights.
