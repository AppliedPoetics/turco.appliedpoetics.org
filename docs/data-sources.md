# M0 data sources and licensing

The evaluation data is external and is not committed to the project. Run
`python scripts/fetch_m0_data.py` to create sparse, pinned checkouts under
`data/sources/` and a manifest containing the exact commits.

| Source | M0 role | License/status |
| --- | --- | --- |
| [CMUdict](https://github.com/cmusphinx/cmudict), commit `74790861` | ARPABET pronunciations and stress | The upstream dictionary data has a permissive BSD-style license. Its copyright and conditions are preserved in `src/form_model/resources/cmudict/LICENSE`. |
| [Prosodic](https://github.com/quadrismegistus/prosodic) 3.10.0 | IPA, syllables, metrical parses, phonetic rhyme relations | Apache-2.0 according to the package metadata and bundled license. The project pins version 3.10.0. eSpeak supplies pronunciations for words absent from Prosodic's dictionary. |
| [Haider metrical corpora](https://github.com/tnhaider/metrical-tagging-in-the-wild), commit `3934b28b` | Gold meter templates | No repository-wide license was found. Individual EPG64 TEI files contain Project Gutenberg availability notices. Review redistribution and release terms separately rather than treating the corpus as unconditionally licensed. |
| [Chicago Rhyming Poetry Corpus](https://github.com/sravanareddy/rhymedata), commit `ba254240` | Gold stanza rhyme schemes | The README states that the poetry is public domain. Raw annotations, not only end-word files, are used for evaluation. |
| [PoeTree.en 1.0.0](https://zenodo.org/records/17414036), DOI `10.5281/zenodo.17414036` | M4 real English poems | PoeTree licenses `en` as CC BY-SA 4.0, but underlying Gutenberg rights are not worldwide per-poem clearance. Ingestion additionally requires the strict source-level rights manifest described in [M4](m4.md). |

## Why CMUdict is vendored

The **dictionary data** and the **`cmudict` Python wrapper** have different
licenses. The data is permissively licensed; the PyPI `cmudict` 1.1.3 wrapper
is GPLv3-or-later. This project reads the upstream data directly and does not
depend on that wrapper. The pinned dictionary and its license are included as
package data so installed command-line analysis works without a network call.

## Corpus-version note

The project outline describes the English Haider sample as 64 poems and 1,212
lines. The pinned meter directory currently parsed by this project contains 62
poems and 1,218 `<l>` elements. Six are unannotated non-verse lines, leaving
1,212 evaluated gold lines—the same line count as the outline, but not the same
poem count. Reports always include actual observed and evaluated counts so
upstream composition changes cannot be hidden behind the older figures.
