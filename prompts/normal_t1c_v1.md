# Normal brain, T1 contrast-enhanced, from a glioma reference — prompt normal_t1c_v1

Синтетический **негатив** для проверки гипотезы «происхождение снимка = признак класса глиомы» (30.11.2026, строка «Синтетические негативы» в CONTEXT). Референсы — те же 52 глиомы теста (`S_test_refs`), что у двойников S-test, но опухоли быть не должно. Вариант `{acquisition}` берётся у принятого S-test-двойника того же референса, так что пара «двойник с глиомой / двойник без опухоли» различается только наличием опухоли (насколько генератор это соблюдает — проверяется глазами, до любого прогона моделей).

Текст — промпт v4 (`glioma_t1c_v4.md`) с заменой блока Pathology на блок Anatomy. Плоскость, последовательность, обёртка и список запретов те же.

## Prompt

```
Generate one new brain MRI slice. The attached image is a real reference from the same
dataset: match its MRI sequence, its imaging plane and its general look, but do not
reproduce its anatomy, its head shape or its tumor. This must be a different patient
whose brain is normal.

Image:
- Same plane as the reference.
- T1-weighted post-contrast (gadolinium) MRI, single grayscale slice, black background,
  whole head visible.
- Acquisition and export: {acquisition}.
- Typical hospital image quality: slightly soft, moderate noise, like a JPEG exported from a
  clinical PACS viewer. Not a crisp, high-contrast textbook illustration.

Anatomy:
- A normal brain for this plane and level: no tumor, no mass, no lesion, no edema,
  no abnormal enhancement, no midline shift.
- The normal enhancement of a post-contrast scan may be visible, as in any healthy patient:
  vessels, dural sinuses, choroid plexus.
- Do not copy the tumor of the reference in any form.

Do not add: text, letters, numbers, scale bars, arrows, markers, bounding boxes, color,
multiple panels, borders, watermarks, or a 3D/illustration look.
```

## Вариации

| Параметр | Откуда |
|---|---|
| `{acquisition}` | как у S-test-двойника того же референса (`generated/manifest.csv`, purpose `s_test`); если двойника нет — случайно из списка v3/v4 |
