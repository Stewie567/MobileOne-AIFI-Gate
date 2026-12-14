"""Build a project-local Ultralytics 8.4.50 tree without changing site-packages."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SHA = "6a611bb9c7d771ceb583971b91360648e810a07c8aa2ba93f61cea275dc78df8"


def prepare(wheel):
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the official ultralytics-8.4.50-py3-none-any wheel")
    dest = ROOT / "ultralytics"
    if dest.exists():
        raise FileExistsError("Move the existing project-local ultralytics directory before rebuilding.")
    with TemporaryDirectory(dir=ROOT) as tmp:
        with ZipFile(wheel) as z:
            z.extractall(tmp, [n for n in z.namelist() if n.startswith("ultralytics/")])
        pkg = Path(tmp) / "ultralytics"
        nn = pkg / "nn"
        ext = ROOT / "extensions"
        (nn / "AddModules").mkdir()
        (nn / "AddModules/__init__.py").touch()
        for name in ("MobileOne.py", "Ghostnetv1.py", "ShuffleNetV1.py"):
            shutil.copyfile(ext / name, nn / "AddModules" / name)
        shutil.copyfile(ext / "gate.py", nn / "modules/gate.py")
        with (nn / "modules/block.py").open("a", encoding="utf8") as f:
            f.write("\nfrom .gate import AIFI_Gate  # historical checkpoint path\n")
        with (nn / "modules/__init__.py").open("a", encoding="utf8") as f:
            f.write("\nfrom .gate import AIFI_Gate\n")
        path = nn / "tasks.py"
        s = path.read_text(encoding="utf8")
        s = s.replace("from ultralytics.nn.modules import (", """from ultralytics.nn.AddModules.MobileOne import MobileOne
from ultralytics.nn.AddModules.ShuffleNetV1 import shufflenet_v1_x0_5
from ultralytics.nn.AddModules.Ghostnetv1 import Ghostnetv1
from ultralytics.nn.modules import (
    AIFI_Gate,""", 1)
        s = s.replace("            A2C2f,", "            MobileOne,\n            A2C2f,", 1)
        s = s.replace("        elif m is AIFI:\n            args = [ch[f], *args]", """        elif m in (AIFI, AIFI_Gate):
            c2 = ch[f]
            args = [c2, *args]
        elif m in (shufflenet_v1_x0_5, Ghostnetv1):
            m = m(*args)
            c2 = m.width_list""", 1)
        s = s.replace("                    m.fuse()  # remove one2many head",
                      "                    m.fuse()  # remove one2many head\n                if hasattr(m, 'reparameterize'):\n                    m.reparameterize()", 1)
        # Multi-output comparison backbones provide the five pyramid levels as a list.
        s = s.replace("            x = m(x)  # run\n            y.append(x if m.i in self.save else None)  # save output", """            x = m(x)
            if getattr(m, "_belt_pyramid", False):
                maps = [None] * (5 - len(x)) + list(x)
                y.extend(v if j in self.save else None for j, v in enumerate(maps))
                x = maps[-1]
            else:
                y.append(x if m.i in self.save else None)""", 1)
        s = s.replace("        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)  # module",
                      """        if i == 0:
            offset = 0
        if isinstance(c2, list) and isinstance(m, torch.nn.Module):
            m_ = m
            m_._belt_pyramid = True
            offset = 4
        else:
            m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)""", 1)
        s = s.replace("m_.type = i, f, t", "m_.type = i + offset, f, t", 1)
        s = s.replace("save.extend(x % i for x in", "save.extend(x % (i + offset) for x in", 1)
        s = s.replace("        ch.append(c2)\n    return torch.nn.Sequential", """        if getattr(m_, "_belt_pyramid", False):
            ch.extend([0] * (5 - len(c2)) + c2)
        else:
            ch.append(c2)
    return torch.nn.Sequential""", 1)
        if not all(token in s for token in ("m.reparameterize()", "offset = 4", "AIFI, AIFI_Gate", "maps = [None]")):
            raise RuntimeError("Unexpected parser layout")
        compile(s, str(path), "exec")
        path.write_text(s, encoding="utf8")
        pkg.rename(dest)
    print("Project-local model modules ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    arg = parser.parse_args()
    if arg.wheel:
        prepare(arg.wheel)
    else:
        with TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--only-binary=:all:",
                            "--dest", tmp, "ultralytics==8.4.50"], check=True)
            prepare(next(Path(tmp).glob("ultralytics-*.whl")))
