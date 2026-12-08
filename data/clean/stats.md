# Clean data statistics

Written by `python data/clean.py`; do not edit by hand. Pairs per corpus after each step
(rules run in this order; a removed pair is counted under the first rule that removed it).

| | TED2020 | QED | Tatoeba | wikimedia | Tanzil | tldr-pages | GNOME | KDE4 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw pairs | 6,136 | 3,231 | 349 | 50,989 | 97,460 | 676 | 52,222 | 33,807 | 244,870 |
| − no_letters | 83 | 2 | 0 | 166 | 481 | 0 | 149 | 118 | 999 |
| − copy | 2 | 36 | 0 | 437 | 11 | 0 | 3,830 | 1,533 | 5,849 |
| − too_long | 1 | 0 | 0 | 123 | 0 | 0 | 9 | 1 | 134 |
| − wiki_reference | 0 | 0 | 0 | 13,290 | 0 | 0 | 0 | 0 | 13,290 |
| − ui_artifact | 0 | 0 | 0 | 0 | 0 | 0 | 6,769 | 10,567 | 17,336 |
| − duplicate_pair | 77 | 1,523 | 11 | 5,354 | 4,934 | 349 | 37,098 | 5,128 | 54,474 |
| − wrong_language | 49 | 190 | 5 | 1,665 | 632 | 10 | 98 | 670 | 3,319 |
| − length_ratio | 4 | 15 | 0 | 251 | 2,761 | 0 | 34 | 478 | 3,543 |
| − misaligned | 409 | 140 | 3 | 1,261 | 27,902 | 0 | 867 | 4,409 | 34,991 |
| − dev_overlap | 7 | 7 | 0 | 108 | 0 | 0 | 3 | 2 | 127 |
| **train** | 5,209 | 1,241 | 330 | 26,706 | 60,739 | 317 | 3,365 | 10,901 | 108,808 |
| **dev** | 295 | 77 | 0 | 1,628 | 0 | 0 | 0 | 0 | 2,000 |

## Fixes (pairs changed, not removed)

| fix | TED2020 | QED | Tatoeba | wikimedia | Tanzil | tldr-pages | GNOME | KDE4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| whitespace | 6,053 | 5 | 0 | 8,780 | 0 | 0 | 60 | 0 |
| uz_apostrophe | 580 | 0 | 33 | 8,017 | 0 | 10 | 16,737 | 8,265 |
| tr_apostrophe | 24 | 0 | 0 | 1,900 | 1,252 | 0 | 0 | 6 |
| cyrillic_to_latin | 5 | 13 | 29 | 105 | 97,460 | 0 | 0 | 0 |
| ui_accelerator | 0 | 0 | 0 | 0 | 0 | 0 | 10,236 | 4,381 |

## Limits

```json
{
  "max_chars": 1000,
  "length_ratio": {
    "low": 0.228,
    "high": 5.96,
    "how": "Tukey fences (3.0 * IQR) on log(len(uz) / len(tr)) of the pairs left after the per-pair rules"
  },
  "lid": {
    "min_words": 4,
    "min_prob": 0.5,
    "accept": {
      "uz": [
        "uzn_Latn"
      ],
      "tr": [
        "crh_Latn",
        "tur_Latn"
      ]
    }
  },
  "labse": {
    "model": "sentence-transformers/LaBSE",
    "revision": "836121a0533e5664b21c7aacc5d22951f2b8b25b",
    "min": 0.5
  },
  "near_overlap": {
    "ngram": 8,
    "share": 0.5
  },
  "dev": {
    "size": 2000,
    "corpora": [
      "TED2020",
      "QED",
      "wikimedia"
    ],
    "seed": 42
  }
}
```

## Test leakage

No training pair matches a FLORES-200 or X-WMT test sentence.

## Examples of removed pairs

Three random examples per rule (seed 0).

### no_letters (999)

| id | uz | tr | detail |
|---|---|---|---|
| GNOME:50709 | 10 | 10 | uz is '10' |
| Tanzil:78223 | Shunga binoan inson urug'lik paytida, ya'ni, ona qorniga o'tganda va inson bo'lib yaralganda, Allohning Robb ekanligini … | [4,176; 30,30; 33,72; 57,8] | tr is '[4,176; 30,30; 33,72; 57,8]' |
| GNOME:40233 | 20 | 20 | uz is '20' |

### copy (5,849)

| id | uz | tr | detail |
|---|---|---|---|
| GNOME:35215 | keyboard label | keyboard label | uz and tr are the same text |
| wikimedia:33047 | Diriliş Ertuğrul Turgut Alp ölecek mi? \| STAR“. | Diriliş Ertuğrul Turgut Alp ölecek mi? \| STAR". | uz and tr are the same text |
| GNOME:26851 | calendar:MY | calendar:MY | uz and tr are the same text |

### too_long (134)

| id | uz | tr | detail |
|---|---|---|---|
| GNOME:8241 | Andoza kodlash usuli. Qabul qilinadigan qiymatlar: "armscii-8", "Big5", "Big5-HKSCS", "EUC-JP", "EUC-KR", "gb18030", "GB… | Öntanımlı kodlama. Kabul edilebilir değerler: "armscii-8", "Big5", "Big5-HKSCS", "EUC-JP", "EUC-KR", "gb18030", "GB2312"… | uz has 1099 characters > 1000 |
| GNOME:3545 | Andoza kodlash usuli. Qabul qilinadigan qiymatlar: "armscii-8", "Big5", "Big5-HKSCS", "EUC-JP", "EUC-KR", "gb18030", "GB… | Öntanımlı kodlama. Kabul edilebilir değerler: "armscii-8", "Big5", "Big5-HKSCS", "EUC-JP", "EUC-KR", "gb18030", "GB2312"… | uz has 1099 characters > 1000 |
| wikimedia:50444 | Qishloq aholisining yillar bo'yicha ma'lumotlari 2020 203 2019 215 2018 yil 303 2017 yil 156 2016 yil 227 2015 yil 222 2… | Yıllara göre köy nüfus verileri 2020 203[3] 2019 215[3] 2018 303[3] 2017 156[3] 2016 227[3] 2015 222[3] 2014 237[3] 2013… | uz has 1184 characters > 1000 |

### wiki_reference (13,290)

| id | uz | tr | detail |
|---|---|---|---|
| wikimedia:47706 | 6 ekim 2021da asl nusxadan arxivlandi. ↑ „Saat Kuleleri 2001 - İzmit Saat Kulesi“. | Söylenti. 6 Ekim 2021 tarihinde kaynağından arşivlendi. ↑ "Saat Kuleleri 2001 - İzmit Saat Kulesi". | 'arxivlan' in uz |
| wikimedia:21594 | ↑ „Index-Anatolicus: Türkiye yerleşim birimleri envanteri“ (Türkçe). nisanyanmap.com. | ↑ Nişanyan, Sevan. "Index-Anatolicus: Türkiye yerleşim birimleri envanteri". nisanyanmap.com. 13 Şubat 2021 tarihinde ka… | '↑' in uz |
| wikimedia:29420 | Manbalar | Kaynakça | 'Manbalar' in uz |

### ui_artifact (17,336)

| id | uz | tr | detail |
|---|---|---|---|
| KDE4:10897 | DiffLanguage | DiffLanguage | glued context string in uz: 'fLa' |
| KDE4:897 | Name | ShadeBobsName | glued context string in tr: 'eBo' |
| KDE4:26560 | SDL - yechimStencils | SDL - KararStencils | glued context string in uz: 'mSt' |

### duplicate_pair (54,474)

| id | uz | tr | detail |
|---|---|---|---|
| Tanzil:63917 | Alloh har narsaga qodir ekanini bilmadingmi? | Bilmez misin ki, Allah her şeye kâdirdir. | same pair as Tanzil:52303 |
| GNOME:8355 | Efiopcha | Etiopik | same pair as GNOME:4171 |
| Tanzil:64424 | Ey iymon keltirganlar! | Ey iman edenler! | same pair as Tanzil:40349 |

### wrong_language (3,319)

| id | uz | tr | detail |
|---|---|---|---|
| KDE4:21168 | monthname year | % 1 -% 2 Hafta% 3monthname year | tr looks like hne_Deva (0.98) |
| wikimedia:4108 | Gazeta muharrir direktori Yurtsan Atakan. | Gazetenin Yayın Yönetmeni Yurtsan Atakan'dır. | uz looks like eus_Latn (1.00) |
| Tanzil:97032 | Albatta u(Qur'on) karamli Rasulning so'zidir. | Bu, onurlu bir elçinin sözüdür. | tr looks like azj_Latn (1.00) |

### length_ratio (3,543)

| id | uz | tr | detail |
|---|---|---|---|
| KDE4:12502 | color | Turuncu Kırmızı 2color | len(uz)/len(tr) = 0.23 outside 0.23-5.96 |
| Tanzil:27010 | Sizning o'zingizga ham o'z uyingizdan yo otalaringizning uylaridan yo onalaringizning uylaridan yo aka-ukalaringizning u… | Kör için bir sorumluluk yoktur. | len(uz)/len(tr) = 14.74 outside 0.23-5.96 |
| Tanzil:71216 | (Bu oyatda johiliyat tuzumining uchta hukmi haqida so'z ketmoqda. Bular: aqlli va ziyrak kishilarning qalbi ikkita bo'la… | Evlatlıklarınızı da oğullarınız kılmamıştır. | len(uz)/len(tr) = 6.68 outside 0.23-5.96 |

### misaligned (34,991)

| id | uz | tr | detail |
|---|---|---|---|
| Tanzil:27783 | Buning ustiga, oz sonli jonzotlarning umri uzun, adadi ko'plarniki qisqa bo'lishi ham tajribada ko'rilgan. Nuh alayhissa… | Sonunda onlar haksızlık yaparken, tufan onları yakalayıverdi. | LaBSE similarity 0.161 < 0.5 |
| Tanzil:64955 | Amal qiluvchi iymonli bo'lsa bo'ldi. Uning kimligidan qat'iy nazar, amali zoye bo'lmaydi.) | En güzel mükafat Allah katındadır". | LaBSE similarity 0.188 < 0.5 |
| Tanzil:16580 | Ularning bu tasarruflari esa, iymonlilar uchun sinov bo'ldi.) | Senin Rabbin görendir. | LaBSE similarity 0.231 < 0.5 |

### dev_overlap (127)

| id | uz | tr | detail |
|---|---|---|---|
| wikimedia:31647 | Ish faoliyati | Eserleri | shares a side with a dev pair |
| QED:1220 | Endi bizda, Bi, Ei, Dji, Ef, va yana bu B,A,G, F bo'lsa keyingisi nima bo'ladi? | Ve eğer elimizde B, A, G, F var ise, ardından neyi bekleriz? | shares a side with a dev pair |
| wikimedia:48698 | Karyerasi | Kariyer | shares a side with a dev pair |
