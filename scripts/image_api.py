"""Request one square PNG. With references use edits; otherwise use generations."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen

from PIL import Image


DEFAULT_BASE = "http://152.70.196.2:8080/v1"
SIZE = 1024


def api_key(base):
    key = os.getenv("LAIEN_API_KEY", "").strip()
    if not key and base == DEFAULT_BASE and Path("/usr/bin/security").exists():
        result = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", "laien_image.images",
             "-a", "production", "-w"], capture_output=True, text=True,
        )
        if result.returncode == 0:
            key = result.stdout.strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("请配置 LAIEN_API_KEY；自定义地址不使用生产钥匙串。")
    return key


def request_image(prompt, refs, *, allow_http=False):
    base = os.getenv("LAIEN_API_BASE", DEFAULT_BASE).rstrip("/")
    scheme = urlsplit(base).scheme
    if scheme != "https" and not (scheme == "http" and allow_http):
        raise ValueError("HTTP 会明文发送密钥和图片。请设置 HTTPS 的 LAIEN_API_BASE，或显式使用 --allow-http。")
    fields = dict(model="gpt-image-2", prompt=prompt, n=1, size=f"{SIZE}x{SIZE}")
    # Supply authentication via stdin, never in argv, temporary files or logs.
    cmd = ["curl", "-q", "-fsS", "--connect-timeout", "15", "--max-time", "600", "-H", "@-"]
    if refs:
        cmd.append(f"{base}/images/edits")
        for name, value in fields.items():
            cmd.extend(["--form-string", f"{name}={value}"])
        for ref in refs:
            with Image.open(ref, formats=["PNG"]) as image:
                image.verify()
            path = str(ref.resolve()).replace("\\", "\\\\").replace('"', '\\"')
            cmd.extend(["-F", f'image=@"{path}";type=image/png'])
    else:
        cmd.extend([f"{base}/images/generations", "-H", "Content-Type: application/json",
                    "--data-binary", json.dumps(fields, ensure_ascii=False)])
    header = f"Authorization: Bearer {api_key(base)}\n".encode()
    response = subprocess.run(cmd, input=header, stdout=subprocess.PIPE, check=True)
    body = json.loads(response.stdout)
    if not isinstance(body, dict) or not isinstance(body.get("data"), list) or not body["data"]:
        raise ValueError("图片接口未返回 data 数组")
    item = body["data"][0]
    if not isinstance(item, dict):
        raise ValueError("图片接口返回的 data[0] 无效")
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"], validate=True)
    url = item.get("url", "")
    if not isinstance(url, str) or urlsplit(url).scheme not in ({"https", "http"} if allow_http else {"https"}):
        raise ValueError("图片接口未返回可用的 b64_json 或下载地址")
    # A signed download URL must never receive the API credential.
    with urlopen(url, timeout=120) as stream:
        return stream.read()


def save_image(prompt, refs, path, *, allow_http=False):
    data = request_image(prompt, refs, allow_http=allow_http)
    with Image.open(io.BytesIO(data)) as image:
        # The gateway can return a higher-resolution square than requested.
        # Keep native pixels; diecut scales artwork to physical dimensions.
        if image.width != image.height or image.width < SIZE:
            raise ValueError(f"图片尺寸异常：{image.size}，需要边长至少 {SIZE} 像素的正方形")
        image.load()
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / "art.png"
            if image.format == "PNG":
                temp.write_bytes(data)
            else:
                image.save(temp, format="PNG")
            temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt_file", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("refs", type=Path, nargs="*")
    parser.add_argument("--start-production", action="store_true", required=True,
                        help="仅在用户明确批准本次生图后使用")
    parser.add_argument("--allow-http", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出文件已存在，请换一个文件名。")
    try:
        save_image(args.prompt_file.read_text(encoding="utf-8"), args.refs,
                   args.output, allow_http=args.allow_http)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"接口调用失败 (curl {error.returncode})\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
