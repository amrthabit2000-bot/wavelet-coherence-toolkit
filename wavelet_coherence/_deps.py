"""Check that the packages needed by the window are installed and recent
enough. Used by Start_Wavelet_GUI.bat (no heavy imports here)."""

import importlib
import re

# lowest versions accepted by this package (see requirements.txt); pandas may
# ask for newer optional readers, then its own minimum is used
MINIMUM = {"numpy": (1, 23), "scipy": (1, 9), "pandas": (1, 5), "matplotlib": (3, 6),
           "openpyxl": (3, 1, 5), "docx": (0, 8, 11), "xlrd": (2, 0, 2)}


def _parse(v):
    p = tuple(int(x) for x in re.findall(r"\d+", str(v))[:3])
    return p + (0,) * (3 - len(p))


def min_version(name):
    """Minimum version of a package: ours, or pandas' if that is higher."""
    need = _parse(".".join(map(str, MINIMUM.get(name, (0,)))))
    try:
        from pandas.compat._optional import VERSIONS
        if VERSIONS.get(name):
            need = max(need, _parse(VERSIONS[name]))
    except Exception:
        pass
    return need


def missing():
    """List of packages that are missing or too old (empty when all is fine)."""
    out = []
    for name in MINIMUM:
        try:
            mod = importlib.import_module(name)
        except ImportError:
            out.append(name + " (not installed)")
            continue
        have = _parse(getattr(mod, "__version__", "0"))
        if have < min_version(name):
            out.append(f"{name} {getattr(mod, '__version__', '?')} (too old)")
    return out


if __name__ == "__main__":
    import sys
    m = missing()
    if m:
        print("Missing or too old: " + ", ".join(m))
    sys.exit(1 if m else 0)
