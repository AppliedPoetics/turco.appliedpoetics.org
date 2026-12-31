# Turco: the Applied Poetics formalism model

A structural reader for poetry and a laboratory for inventing poetic forms.
It answers questions about poems with probabilities and evidence; it does not
write poems or train on subjective judgments of merit.

This project is named for [Lewis Turco](https://www.poetryfoundation.org/poets/lewis-turco), an
influential poet and scholar of odd and invented forms. We love [this book](https://www.unmpress.com/9780826361882/the-book-of-forms/)
in particular. We began this work for two reasons, both of them also references, namely this tweet from [@Anthony_Etherin](https://x.com/Anthony_Etherin/status/2129620675086139481)

> Art resides as much in the process as in the product. Personally, I'd rather AI provide the prompt and I do the hard graft — that's the fun part.

and the development of the [Jev](https://typesafe.ai/) model, both of which reflect uses/views of machine learning (ML)/artificial intelligence (AI)/LLM that
enable creation rather than substitute for it. Both the statement and the model answer fundamental questions about their domains which allow us to, in turn,
ask more complicated and, therefore, more interesting questions.

This model generates nothing; but, it can provide something.

## The desired outcome

Give the model a poem and a typed question:

> Does line 9 scan as `-+-+-+-+-+`?

Receive an auditable answer:

```json
{
  "type": "noul",
  "probabilities": {"true": 0.86, "false": 0.14},
  "evidence": {
    "alternative_parses_retained": true,
    "calibration": "held-out real poems"
  }
}
```

The numbers above illustrate the intended interaction, not a claimed result.
The same interface supports unordered choices and ordered scores, custom
criteria, and explicit uncertainty where no ground truth exists.

A second loop explores new forms **as specifications, never as generated
poems**. A candidate should arrive for a poet's review with its complete spec,
symbolic feasibility evidence, inherited-constraint mix, objective self-tests,
and a novelty score that helps a shortlist span genuinely different ideas.

## Model explainer

For an approachable introduction independent of the API specification, open the
[Turco explainer](https://turco.appliedpoetics.org/) at the service root. Its
standalone source is `src/form_model/static/index.html`; it uses the Applied
Poetics editorial style and includes an interactive reader with locally bundled
public-domain poems. When a visitor asks a structural question, its JavaScript
calls the same-origin `/v1/predict` endpoint; form identification uses the
canonical M7 `/v1/tags` route. No poem text is sent before then.

## API documentation

The inference service exposes Swagger UI at `/docs`, ReDoc at `/redoc`, and its
OpenAPI 3.1 schema at `/openapi.json`. See [the API reference](docs/api.md) for
endpoint examples and limits, or import the checked-in
[`docs/openapi.json`](docs/openapi.json) into Swagger Editor, Postman, or a client
generator.

## Principles

- **Answers need evidence.** Preserve alternative parses, provenance,
  calibration data, and disagreements—not just a winning label.
- **Objective training only.** Analyzer-derived labels may be soft; subjective
  criteria belong to users at inference time, not in the training targets.
- **Real poems require care.** Respect licensing, underlying rights, and
  poem-level evaluation splits.
- **Poets make the judgments.** Software checks structure and diversity; poets
  decide whether a proposed form is worth pursuing.
