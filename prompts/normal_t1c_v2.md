# Normal brain, T1 contrast-enhanced, from a glioma reference — prompt normal_t1c_v2

Как `normal_t1c_v1.md`, плюс два уточнения после пилота 30.11 (до любого прогона моделей на негативах):

1. **Не копировать опухоль в виде «нормальной» структуры.** В v1 двойник `syn_neg_gl_0030` (референс `gl_gg_362`, тёмная кистозная опухоль 28%) получил большую тёмную полость ровно на месте опухоли референса, с тем же тёмным «клубком» снизу — генератор перерисовал опухоль как желудочек. Теперь прямо сказано: на месте опухоли — обычная ткань этого уровня, без полостей и кист; желудочки и борозды нормального размера.
2. **Уровень среза как у референса.** Там же: референс — боковой сагиттальный срез через орбиту, а двойник получил профиль носа и губ, как на срединном срезе (замечание пользователя: «лицо деформировано»). Теперь просим тот же уровень среза и только анатомию этого уровня.

## Prompt

```
Generate one new brain MRI slice. The attached image is a real reference from the same
dataset: match its MRI sequence, its imaging plane, its slice level and its general look,
but do not reproduce its anatomy, its head shape or its tumor. This must be a different
patient whose brain is normal.

Image:
- Same plane and about the same slice level as the reference (for example, the same distance
  from the midline in a sagittal slice); show only the anatomy that is visible at that level.
- T1-weighted post-contrast (gadolinium) MRI, single grayscale slice, black background,
  whole head visible.
- Acquisition and export: {acquisition}.
- Typical hospital image quality: slightly soft, moderate noise, like a JPEG exported from a
  clinical PACS viewer. Not a crisp, high-contrast textbook illustration.

Anatomy:
- A normal brain for this plane and level: no tumor, no mass, no lesion, no edema,
  no abnormal enhancement, no midline shift.
- Where the reference shows its tumor, draw ordinary brain tissue of that region. Do not turn
  the tumor into a cyst, a cavity, an enlarged ventricle or any other dark or bright region.
- Ventricles, sulci and cisterns of normal size and shape for this level.
- The normal enhancement of a post-contrast scan may be visible, as in any healthy patient:
  vessels, dural sinuses, choroid plexus.

Do not add: text, letters, numbers, scale bars, arrows, markers, bounding boxes, color,
multiple panels, borders, watermarks, or a 3D/illustration look.
```

## Вариации

| Параметр | Откуда |
|---|---|
| `{acquisition}` | как у S-test-двойника того же референса (`generated/manifest.csv`, purpose `s_test`); если двойника нет — случайно из списка v3/v4 |
