# Data

## Training data: OPUS uz–tr

The plan was to train on the uz–tr part of the TIL corpus
([turkic-interlingua/til-mt](https://github.com/turkic-interlingua/til-mt)).
That is no longer possible: TIL is downloaded from the Google Cloud bucket
`gs://til-corpus`, and on 8 December 2026 every file there returned
`UserProjectAccountProblem: The project to be billed is associated with a
closed billing account`. We found no mirror on Hugging Face or elsewhere.

TIL is mostly a collection of public OPUS corpora, so we take the uz–tr
corpora from [OPUS](https://opus.nlpl.eu) directly. `data/get_raw.py`
downloads these versions (Moses format, pinned by SHA-256):

| Corpus (download) | Version | Pairs | Domain | License (from the OPUS package) |
|---|---|---:|---|---|
| [TED2020](https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/tr-uz.txt.zip) | v1 | 6,136 | TED talk subtitles | [TED Talks Usage Policy](https://www.ted.com/about/our-organization/our-policies-terms/ted-talks-usage-policy) |
| [QED](https://object.pouta.csc.fi/OPUS-QED/v2.0a/moses/tr-uz.txt.zip) | v2.0a | 3,231 | Educational video subtitles | Research use only |
| [Tatoeba](https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/moses/tr-uz.txt.zip) | v2026-07-08 | 349 | Short example sentences | CC BY 2.0 FR |
| [wikimedia](https://object.pouta.csc.fi/OPUS-wikimedia/v20260327/moses/tr-uz.txt.zip) | v20260327 | 50,989 | Wikipedia translations | CC BY-SA 4.0 |
| [Tanzil](https://object.pouta.csc.fi/OPUS-Tanzil/v1/moses/tr-uz.txt.zip) | v1 | 97,460 | Quran translations (Uzbek side in Cyrillic) | Non-commercial use only |
| [tldr-pages](https://object.pouta.csc.fi/OPUS-tldr-pages/v2026-07-07/moses/tr-uz.txt.zip) | v2026-07-07 | 676 | Command-line help pages | CC BY 4.0 |
| [GNOME](https://object.pouta.csc.fi/OPUS-GNOME/v1/moses/tr-uz.txt.zip) | v1 | 52,222 | Software interface strings | Same as the GNOME sources |
| [KDE4](https://object.pouta.csc.fi/OPUS-KDE4/v2/moses/tr-uz.txt.zip) | v2 | 33,807 | Software interface strings | Same as the KDE sources |

The repository's Apache-2.0 `LICENSE` covers our code only, not this data.
The cleaned files in `data/clean/` keep the licenses of their sources, and
the `corpus` column says which source each pair comes from. Our use is a
course project, not commercial.

### Not used: NLLB / CCMatrix mined pairs

OPUS also offers 1,394,360 uz–tr pairs mined from the web by Meta
(`NLLB v1`; `CCMatrix v1` is the same data with identical scores). We
checked them and left them out:

- OpenLID labels the Uzbek side as Uzbek (Latin) and the Turkish side as
  Turkish in only 22,089 pairs (unique Uzbek sentences). Most of the "Uzbek"
  side is Turkish, Cyrillic Tajik-like text, or repeated garbage such as
  `来い来い来い…` and `dobrííííí…`.
- Even the pairs that pass language identification are mostly not
  translations of each other, for example *Notarius boʻlish oson emas*
  ("being a notary is not easy") paired with *Alevi kardeşlerimiz bizleri
  olduğu gibi tanıyacaktır*.
- NLLB-200, the model we fine-tune, was trained on this mined data already.

## Test and evaluation data

- **FLORES-200** ([flores200_dataset.tar.gz](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz),
  SHA-256 `b8b0b767…11f6`, CC BY-SA 4.0): `dev` (997 sentences) and
  `devtest` (1,012 sentences) in `uzn_Latn`, `tur_Latn` and `eng_Latn`.
  Every system translates `devtest`; settings are chosen on `dev` only.
  `data/get_raw.py` copies the three languages unchanged to
  `data/flores/<split>.<lang>`, one sentence per line; line *i* of every
  language is the same sentence. Not in git, to keep the test sentences out
  of future web-crawled training data.
  - Why not FLORES+, the maintained successor: it is gated on Hugging Face
    (an account and accepting its terms), and most published results,
    NLLB's included, are on FLORES-200. FLORES+ has corrected some
    languages since; we have not checked whether `uzn_Latn` or `tur_Latn`
    changed.
  - FLORES-200 `uzn_Latn` writes oʻ/gʻ and the tutuq belgisi with the ASCII
    apostrophe (`o'zbek`, `ma'no`), so the training data is normalized to
    the same character (see `data/normalize.py`).
- **X-WMT uz–tr test** (600 pairs, MIT,
  [til-mt `xwmt/test/uz-tr`](https://github.com/turkic-interlingua/til-mt/tree/master/xwmt))
  is used only for the leakage check. Its text is tokenized (spaces before
  punctuation).

## Tools

- Language identification: OpenLID
  ([laurievb/OpenLID](https://huggingface.co/laurievb/OpenLID), `lid201-model.ftz`),
  which covers the 201 FLORES languages, `uzn_Latn` and `tur_Latn` included.
- Alignment check: LaBSE
  ([sentence-transformers/LaBSE](https://huggingface.co/sentence-transformers/LaBSE), Apache-2.0),
  cosine similarity of the Uzbek and Turkish sentence embeddings.

## Citations

```bibtex
@inproceedings{tiedemann2012opus,
  title={Parallel Data, Tools and Interfaces in OPUS},
  author={Tiedemann, J{\"o}rg},
  booktitle={Proceedings of the Eighth International Conference on Language Resources and Evaluation (LREC'12)},
  pages={2214--2218},
  year={2012}
}
@inproceedings{mirzakhalov2021large,
  title={A Large-Scale Study of Machine Translation in Turkic Languages},
  author={Mirzakhalov, Jamshidbek and Babu, Anoop and Ataman, Duygu and Kariev, Sherzod and Tyers, Francis and Abduraufov, Otabek and Hajili, Mammad and Ivanova, Sardana and Khaytbaev, Abror and Laverghetta Jr, Antonio and others},
  booktitle={Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  pages={5876--5890},
  year={2021}
}
@article{nllb2022,
  title={No Language Left Behind: Scaling Human-Centered Machine Translation},
  author={{NLLB Team} and Costa-juss{\`a}, Marta R. and others},
  journal={arXiv preprint arXiv:2207.04672},
  year={2022}
}
```
