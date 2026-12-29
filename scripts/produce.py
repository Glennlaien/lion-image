"""Produce LAIEN magnets from design/140_design.md. Existing raw artwork is never recolored in place."""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

if __package__:
    from .image_api import save_image
else:
    from image_api import save_image


SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
CATALOG = ROOT / "design/140_design.md"
TEMPLATE = SCRIPTS / "prompts/production.txt"
REFS = [ROOT / "ref" / name for name in ("base.png", "turnaround.png", "expressions.png")]
PRINT_INPUTS = [SCRIPTS / "diecut.py", SCRIPTS / "print_compensate.py",
                ROOT / "fonts/Rubik.ttf", ROOT / "plates/final.png"]


@dataclass(frozen=True)
class Design:
    number: int
    theme: str
    outfit: str
    pose: str
    expression: str
    accents: str

    @property
    def name(self):
        return f"{self.number:03d}_{self.theme}"


def catalog():
    designs = {}
    for line in CATALOG.read_text(encoding="utf-8").splitlines():
        if not re.match(r"^\|\s*\d{3}\s*\|", line):
            continue
        fields = [part.strip() for part in line.strip("|").split("|")]
        if len(fields) != 6 or not all(fields) or "/" in fields[1]:
            raise ValueError(f"设计清单行无效：{line}")
        number = int(fields[0])
        if number in designs:
            raise ValueError(f"重复编号：{number:03d}")
        designs[number] = Design(number, *fields[1:])
    if designs.keys() != set(range(1, 141)):
        raise ValueError("设计编号必须完整覆盖 001–140")
    return designs


def selection(spec):
    if spec == "all":
        return range(1, 141)
    result = []
    for part in spec.split(","):
        match = re.fullmatch(r"(\d{1,3})(?:-(\d{1,3}))?", part)
        if not match:
            raise ValueError(f"无效编号：{part}")
        start = int(match[1])
        end = int(match[2] or start)
        if not 1 <= start <= end <= 140:
            raise ValueError(f"编号超出范围或逆序：{part}")
        result.extend(range(start, end + 1))
    return dict.fromkeys(result)


def render(design, raw, pdf, preview):
    # Publish only completed files. A failed export can resume from the unmodified PNG.
    pdf.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=pdf.parent) as directory:
        target = Path(directory) / pdf.name
        subprocess.run([sys.executable, "-B", SCRIPTS / "diecut.py", raw,
                        str(design.number), target], check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["pdftoppm", "-scale-to", "1200", "-singlefile", "-png",
                        target, target.with_suffix("")], check=True)
        target.with_suffix(".png").replace(preview)
        target.replace(pdf)


def run(args):
    designs = catalog()
    template = TEMPLATE.read_text(encoding="utf-8")
    refs = [] if args.mode == "generate" else args.ref or REFS
    reference = "Use the reference images as the character model sheet. " if refs else ""
    if args.art_dir.resolve() == args.output.resolve():
        raise ValueError("原图目录与印刷输出目录必须分开，避免覆盖原图。")
    jobs = []
    newest = max(path.stat().st_mtime_ns for path in PRINT_INPUTS)
    for number in selection(args.ids):
        design = designs[number]
        raw = args.art_dir / f"{design.name}.png"
        pdf = args.output / f"{design.name}.pdf"
        preview = pdf.with_suffix(".png")
        if not raw.is_file():
            action = args.mode
        elif (not args.rerender and pdf.is_file() and preview.is_file() and
              min(pdf.stat().st_mtime_ns, preview.stat().st_mtime_ns) >= max(newest, raw.stat().st_mtime_ns)):
            action = "skip"
        else:
            action = "render"
        print(f"{design.name}: {action}")
        if action != "skip":
            jobs.append((design, raw, pdf, preview, action))
    calls = sum(job[-1] == args.mode for job in jobs)
    print(f"待输出 {len(jobs)} 款，需要 API 请求 {calls} 次", flush=True)
    if args.dry_run or not jobs:
        return
    if calls and args.offline:
        raise ValueError("离线模式缺少原图，未调用 API。")
    if not shutil.which("pdftoppm"):
        raise ValueError("需要 pdftoppm，请先安装 Poppler。")
    for design, raw, pdf, preview, action in jobs:
        print(f"处理 {design.name}", flush=True)
        if action == args.mode:
            prompt = template.format(reference=reference, **vars(design))
            save_image(prompt, refs, raw, allow_http=args.allow_http)
        render(design, raw, pdf, preview)
        print(f"完成 {pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", help="027、001-030、001,027,081-090 或 all")
    parser.add_argument("--mode", choices=["edit", "generate"], default="edit", help="缺图时默认使用多图参考编辑")
    parser.add_argument("--ref", action="append", type=Path, help="替换默认参考图，可重复传入 PNG")
    parser.add_argument("--art-dir", type=Path, default=ROOT / "production/originals")
    parser.add_argument("--output", type=Path, default=ROOT / "production/exports")
    parser.add_argument("--offline", action="store_true", help="仅使用本地原图")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--dry-run", action="store_true", help="仅列出计划，不请求、不写文件")
    action.add_argument("--start-production", action="store_true", help="仅在用户明确批准本批编号后使用")
    parser.add_argument("--rerender", action="store_true", help="重新导出已有原图，不重复调色")
    parser.add_argument("--allow-http", action="store_true", help="允许明文 HTTP 传输密钥、提示词和参考图")
    args = parser.parse_args()
    if args.ref and args.mode == "generate":
        parser.error("文生图不接受参考图，请使用 --mode edit。")
    try:
        run(args)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"{error.cmd[0]} 执行失败，退出码 {error.returncode}，已停止批次。\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
