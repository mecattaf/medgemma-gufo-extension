# Third-party notices

This extension is an independent port. It is not made, endorsed or supported by
Google, ggml-org, the author of the gemma4 extension or the Gufo project. Its own
source is MIT (see `LICENSE`). Everything below is third-party material and keeps
its own licence; the texts are in `LICENSES/`.

## Source code

| Material | Where | Upstream and pin | Licence |
| --- | --- | --- | --- |
| Gemma 4 engine donor | the engine sources at the repository root, with the changes listed in `VENDORED.md` | `franzmoca/gemma4-gufo-extension` at `5a6a986e480a8bc79c46a46a7f641b2c66d7fc4f` (0.3.0) | MIT, Copyright (c) 2026 Francesco Moca: `LICENSES/gemma4.txt` |
| Gufo kernel excerpts | copied kernel sources inside the engine; the original revision is in each file header | Gufo, `gufo-org/gufo` | MIT, Copyright (c) 2026 gufo contributors: `LICENSES/gufo.txt` |
| Gufo public headers | included at build time from the Gufo SDK, not copied | Gufo 0.41.0 (API 0.3.76) | MIT |

## Model weights (not redistributed)

No weights are in this repository, and building or loading the extension does not download them; `gufo model install` does, on request. The
weights are provided by Google under the Health AI Developer Foundations (HAI-DEF)
terms of use and prohibited use policy:
<https://developers.google.com/health-ai-developer-foundations/terms>. The terms
bind the person who obtains and uses the weights. The pins and hashes of the files
this extension accepts are in `docs/WEIGHTS.md`.

| Component | Pin | Licence |
| --- | --- | --- |
| `google/medgemma-2-26B-A4B-it` | revision `7b3cfd24a9016d61812993108993b225c840f38e` | HAI-DEF terms |
| `ggml-org/medgemma-2-26B-A4B-it-GGUF` (conversion of the above) | revision `81e8c820099d82ce84cdc907dcc9618f9749e976` | HAI-DEF terms (the files' `general.license.name` says `health-ai-developer-foundations`) |
