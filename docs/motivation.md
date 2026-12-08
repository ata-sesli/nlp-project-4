# Why Uzbek → Turkish, and why it is hard

Evidence for two claims of the project: people need Uzbek–Turkish translation, and there is very little direct
parallel data to build it from, so systems usually translate through English. Figures were collected on
8–9 December 2026; sources are at the end.

## 1. Who needs it

Uzbek and Turkish are both Turkic languages and share much grammar and vocabulary, but a Turkish speaker cannot
simply read Uzbek, or the other way round. The two countries are closely tied:

| | Figure | Source |
|---|---|---|
| Uzbek speakers | about 34–36 million (Northern and Southern Uzbek) | Ethnologue, via Wikipedia [1] |
| Turkish speakers | about 85 million first-language, 91 million in total | Wikipedia [2] |
| Trade, Uzbekistan–Türkiye | about $3 billion in 2025; both governments aim for $5 billion a year | Uzbek Foreign Ministry [3], Hürriyet Daily News [4] |
| Uzbek citizens with a Turkish residence permit | 58,747 (7th largest group); 5,960 on student permits, 15,714 on family permits; count as of 3 April, report year not stated (about 2025) | Turkish migration service, via Tashkent Times [5] |
| Uzbek citizens who travelled to Türkiye for tourism | 268,976 in 2025, up 17.4% from 2024 | Statistics Agency of Uzbekistan [6] |

The people behind these numbers are students, workers and families in Türkiye who deal with Turkish forms, schools,
hospitals and employers; businesses trading between the two countries; and travellers in both directions.

Some sources disagree: one report gives $2.6 billion for 2024 trade and another $3.5 billion [7]; we quote the
official Uzbek figure for 2025. We did not find a YÖK figure for Uzbek students in Turkish universities; the student
permit count above is the closest official number.

## 2. How little direct data there is

All parallel data in [OPUS](https://opus.nlpl.eu), the largest open collection, for the three language pairs, from
the OPUS API (latest version of each corpus, 9 December 2026):

| Pair | All OPUS pairs | Mined from the web | Translated by people | Clean, ours |
|---|---:|---:|---:|---:|
| Uzbek–Turkish | 3,033,590 | 2,788,720 | **244,870** | **108,808** |
| Uzbek–English | 32,590,411 | 30,983,866 | 1,606,545 | – |
| Turkish–English | 276,508,922 | 190,422,035 | 78,362,175 | – |

- **Mined from the web** means sentence pairs found automatically by a model that judges two web sentences to be
  translations (CCMatrix, NLLB, HPLT, CCAligned, MaCoCu, WikiMatrix, GoURMET). Turkish–English also has 7.7 million
  pairs that are not sentences (XLEnt names, Wikipedia titles), left out of both columns. Mined pairs are noisy: in
  the Uzbek–Turkish samples we read, most were not translations of each other (see
  [data/README.md](../data/README.md)). CCMatrix and NLLB hold the same 1,394,360 Uzbek–Turkish pairs, so the
  mined Uzbek–Turkish data is really half of what OPUS lists.
- **Translated by people** is everything else: subtitles, TED talks, Wikipedia translations, software interfaces,
  the Quran, Tatoeba. These are the 244,870 Uzbek–Turkish pairs we started from; cleaning left 108,808
  ([README](../README.md#data)).
- Turkish–English has about **320 times** as much human-translated data as Uzbek–Turkish (78.4 million against
  244,870). Most of it is OpenSubtitles (73.5 million); without it, Turkish–English still has about 4.9 million,
  20 times more.
- Uzbek–English has about **6.6 times** as much (1.6 million), but 1.37 million of it is a single source,
  Wikipedia's Content Translation tool, where translators usually start from a machine translation and correct it.
  So the first step of the pivot, Uzbek → English, is a low-resource pair too.

These numbers replace the TIL figures in our plan (254.8K / 559.7K / 39.9M pairs): the TIL corpus can no longer be
downloaded (see [data/README.md](../data/README.md)), and TIL was largely built from the same OPUS corpora.

## 3. What is lost when translating through English

Uzbek and Turkish are close in structure; English is not. Going Uzbek → English → Turkish adds two translation
steps through a language that is missing information both languages share, or that forces information neither
language needs:

- **Gender.** Uzbek *u* and Turkish *o* mean "he", "she" or "it". English must choose, so the pivot has to guess
  from context, and a wrong guess can carry into the Turkish (for example a wrong noun or name later in the
  sentence). Direct translation never has to guess. In the FLORES-200 devtest, 86 of the 1,012 English sentences
  contain *he*, *she*, *his*, *her* or *him*; 11 contain *she* (for example lines 144, 243, 275 and 288, where the
  Uzbek has only *u* / *uning*).
- **Formal and informal "you".** Uzbek *siz / sen* and Turkish *siz / sen* match one to one, but English has only
  *you*. A pivot system cannot keep the difference. FLORES-200 is written in a formal register (27 devtest Uzbek
  sentences use *siz*, none use *sen*), so FLORES cannot measure this; the contrast tests (task #18) will.
- **Word order.** Uzbek and Turkish are both subject–object–verb (*Men kitob o'qidim* / *Ben kitap okudum*,
  "I book read"). English is subject–verb–object, so the pivot reorders the sentence twice.
- **Suffix chains.** Both languages build words from a stem and a chain of suffixes in almost the same order:
  Uzbek *kitob-lar-imiz-dan* and Turkish *kitap-lar-ımız-dan* are both "book-PLURAL-our-FROM", English *from our
  books*. Uzbek *o'qiy olmadim* and Turkish *okuyamadım* are both "I could not read". The pivot breaks the chain
  into separate English words and has to build it again in Turkish.

Whether these losses show up in practice is part of what the project measures: the pivot and direct systems are
scored on the same FLORES-200 devtest, and the contrast tests check gender, *siz/sen*, negation and tense directly.

## Sources

1. Uzbek language, Wikipedia (speaker figures from Ethnologue): https://en.wikipedia.org/wiki/Uzbek_language
2. Turkish language, Wikipedia: https://en.wikipedia.org/wiki/Turkish_language
3. Ministry of Foreign Affairs of Uzbekistan, "Uzbekistan–Türkiye: from trade to expanded economic interaction":
   https://pakistan.mfa.uz/en/news/uzbekistan-turciia-ot-torgovli-k-rassireniiu-ekonomiceskogo-vzaimodeistviia
4. Hürriyet Daily News, "Türkiye, Uzbekistan target $5 billion in trade":
   https://www.hurriyetdailynews.com/turkiye-uzbekistan-target-5-billion-in-trade-228825
5. Tashkent Times, "Uzbeks 7th in ranking of foreigners with Turkey residence permits":
   https://www.tashkenttimes.uz/world/14999-uzbeks-7th-in-ranking-of-foreigners-with-turkey-residence-permits
6. Statistics Agency of Uzbekistan, "In 2025, more than 268 thousand Uzbeks travelled to Türkiye":
   https://stat.uz/en/press-center/news-of-committee/66679-2025-jilda-268-mingdan-zijod-zbekistonliklar-turkiyaga-borgan-4
7. Daryo, "Uzbekistan–Turkey trade hits $2.6bn": https://daryo.uz/en/2025/10/15/uzbekistan-turkey-trade-hits-26bn-up-35-since-2018/
8. OPUS API, corpus sizes per language pair: `https://opus.nlpl.eu/opusapi/?source=tr&target=uz&preprocessing=moses&version=latest`
   (and `source=en&target=uz`, `source=en&target=tr`)
