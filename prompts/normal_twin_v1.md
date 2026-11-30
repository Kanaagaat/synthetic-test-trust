# Twin of a real tumor-free test image — prompt normal_twin_v1

Синтетический **негатив** — двойник реального снимка без опухоли из теста (45 снимков; 30.11.2026, строка «Синтетические негативы» в CONTEXT). Нужен, чтобы S-test стал заменой реального теста не только для глиом: в «S-test с негативами» и глиомы, и снимки без опухоли заменены двойниками, менингиомы и гипофизарные остаются реальными, наборы спарены снимок в снимок.

Реальные снимки без опухоли разнородны (T2, FLAIR, T1, сагиттальные T1, есть похожие на КТ и DWI), поэтому промпт просит повторить **вид исследования** референса, а не T1c. Список `{acquisition}` — тот же, что в v3/v4 (сканер, окно, кадрирование); вид исследования он не задаёт.

## Prompt

```
Generate one new brain scan slice. The attached image is a real reference from the same
dataset: match its imaging modality and sequence (whatever they are), its imaging plane,
its contrast and its general look, but do not reproduce its anatomy or its head shape.
This must be a different patient whose brain is normal.

Image:
- Same modality, sequence and plane as the reference.
- Single grayscale slice, black background, whole head visible.
- Acquisition and export: {acquisition}.
- Typical hospital image quality: slightly soft, moderate noise, like a JPEG exported from a
  clinical PACS viewer. Not a crisp, high-contrast textbook illustration.

Anatomy:
- A normal brain for this plane and level: no tumor, no mass, no lesion, no edema,
  no abnormal signal, no midline shift.

Do not add: text, letters, numbers, scale bars, arrows, markers, bounding boxes, color,
multiple panels, borders, watermarks, or a 3D/illustration look.
```

## Вариации

| Параметр | Откуда |
|---|---|
| `{acquisition}` | случайно из списка v3/v4 |
