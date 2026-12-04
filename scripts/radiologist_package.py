"""Blinded package for an expert (radiologist) annotation of the real test gliomas and their twins.

    python3 scripts/radiologist_package.py        # system python3: needs Pillow and openpyxl (not in .venv)

155 images: the 52 real test glioma images, their 51 accepted OpenAI twins (s_test) and the 52 Gemini twins
(s_test_gemini), shuffled with a seed drawn at run time and renamed img_001..img_155. Every image goes through the
same final step (grayscale, 512x512, JPEG quality 95, no metadata), so the file itself does not tell its origin.
The radiologist draws a box around every glioma (makesense.ai, YOLO export) and fills a table: tumor visible,
number of tumors, plausibility 1-5, real / generated / unsure. The box rule is the radiologist's (default: tumor
without edema), written on the "Протокол" sheet.

Outputs (radiologist/ is never exported to the public repository):
  radiologist/package/            what is sent: images/, оценки.xlsx, пример.jpg (instruction is built separately)
  radiologist/key/key.csv         PRIVATE: id -> source, original file, reference; seed in key/seed.txt
"""
import csv
import random
import secrets
import shutil
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SUBSET = (ROOT / "data" / "subset_v1" if (ROOT / "data" / "subset_v1").exists()
          else ROOT.parent / "bonus_task" / "data" / "subset_v1")
OUT = ROOT / "radiologist"
PKG = OUT / "package"
SIZE = 512


def real_gliomas():
    out = []
    for r in csv.DictReader(open(SUBSET / "split_manifest.csv")):
        if r["split"] != "test":
            continue
        lab = SUBSET / "labels" / "test" / (Path(r["file"]).stem + ".txt")
        if lab.exists() and any(l.split()[0] == "0" for l in lab.read_text().splitlines() if l.strip()):
            out.append({"source": "real", "file": SUBSET / "images" / "test" / r["file"], "reference": r["file"]})
    return out


def twins(purpose):
    latest = {}
    for r in csv.DictReader(open(ROOT / "generated" / "manifest.csv")):
        if r["purpose"] == purpose and r["status"] == "labeled":
            latest[r["refs"]] = r  # manifest is chronological: the last labeled twin of a reference wins
    return [{"source": {"s_test": "openai", "s_test_gemini": "gemini"}[purpose], "file": ROOT / r["file"],
             "reference": ref} for ref, r in sorted(latest.items())]


def to_blind(src, dst):
    im = Image.open(src).convert("L")
    if im.size != (SIZE, SIZE):
        side = max(im.size)
        canvas = Image.new("L", (side, side), 0)
        canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
        im = canvas.resize((SIZE, SIZE), Image.LANCZOS)
    Image.frombytes("L", im.size, im.tobytes()).save(dst, "JPEG", quality=95)  # fresh image: no EXIF/ICC/comments


def ratings_xlsx(ids, path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "Оценки"
    head = ["Снимок", "Опухоль видна", "Число опухолей", "Правдоподобие (1–5)", "Настоящий или сгенерированный",
            "Комментарий"]
    ws.append(head)
    for i in ids:
        ws.append([i, None, None, None, None, None])
    for c, w in zip("ABCDEF", (12, 16, 16, 20, 30, 50)):
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDEBF7")
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    ws.freeze_panes = "B2"
    n = len(ids) + 1
    for rng, formula in ((f"B2:B{n}", '"да,нет"'), (f"D2:D{n}", '"1,2,3,4,5"'),
                         (f"E2:E{n}", '"настоящий,сгенерированный,не уверен"')):
        dv = DataValidation(type="list", formula1=formula, allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(rng)
    dv = DataValidation(type="whole", operator="between", formula1="0", formula2="10", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"C2:C{n}")

    pr = wb.create_sheet("Протокол")
    rows = [("Вопрос", "Ответ"),
            ("Как Вы обводили глиому (с отёком или без; как поступали с неконтрастирующими опухолями)", ""),
            ("Другие правила, которых Вы придерживались", ""),
            ("Специальность и стаж работы (для описания разметчика в статье)", ""),
            ("Сколько времени заняла разметка (примерно)", ""),
            ("Общие впечатления о сгенерированных снимках, если заметили (что выдаёт их)", "")]
    for r in rows:
        pr.append(r)
    pr.column_dimensions["A"].width = 70
    pr.column_dimensions["B"].width = 70
    for cell in pr[1]:
        cell.font = Font(bold=True)
    for row in pr.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def example(path, stem="gl_Tr_gl_0505_8a2367"):
    """A training glioma (not among the 155) with its dataset box: shows the format, not the exact extent.
    Chosen by eye (30.11) among single-box training gliomas of medium size: a clearly enhancing coronal tumor."""
    lab = SUBSET / "labels" / "train" / f"{stem}.txt"
    x, y, w, h = [float(v) for v in lab.read_text().split()[1:5]]
    img = next((SUBSET / "images" / "train").glob(lab.stem + ".*"))
    im = Image.open(img).convert("L").resize((SIZE, SIZE)).convert("RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([(x - w / 2) * SIZE, (y - h / 2) * SIZE, (x + w / 2) * SIZE, (y + h / 2) * SIZE],
                outline=(255, 210, 0), width=3)
    im.save(path, "JPEG", quality=92)
    return img.name


def main():
    items = real_gliomas() + twins("s_test") + twins("s_test_gemini")
    counts = {s: sum(i["source"] == s for i in items) for s in ("real", "openai", "gemini")}
    assert counts == {"real": 52, "openai": 51, "gemini": 52}, counts
    seed = secrets.randbits(32)
    random.Random(seed).shuffle(items)
    if PKG.exists():
        shutil.rmtree(PKG)
    (PKG / "images").mkdir(parents=True)
    (OUT / "key").mkdir(parents=True, exist_ok=True)
    ids = []
    with open(OUT / "key" / "key.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "file", "reference"])
        for k, it in enumerate(items, 1):
            i = f"img_{k:03d}"
            to_blind(it["file"], PKG / "images" / f"{i}.jpg")
            w.writerow([i, it["source"], str(it["file"].relative_to(ROOT.parent)), it["reference"]])
            ids.append(i)
    (OUT / "key" / "seed.txt").write_text(f"{seed}\n")
    ratings_xlsx(ids, PKG / "оценки.xlsx")
    ex = example(PKG / "пример.jpg")
    print(f"{len(ids)} images -> {PKG / 'images'}; counts {counts}; key -> {OUT / 'key' / 'key.csv'}; example from {ex}")


if __name__ == "__main__":
    main()
