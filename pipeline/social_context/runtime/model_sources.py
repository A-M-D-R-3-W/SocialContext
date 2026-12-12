"""Prepare pinned model sources before importing their Python packages."""

import subprocess
import sys

from ..settings import GP_DA3_COMMIT


def gp_prepare_da3_source(cache_root):
    gp_da3_root = cache_root / ("da3_source_" + GP_DA3_COMMIT[:10])
    if not (gp_da3_root / "src/depth_anything_3/api.py").is_file():
        gp_da3_root.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "init", "-q", str(gp_da3_root)])
        subprocess.check_call([
            "git", "-C", str(gp_da3_root), "fetch", "-q", "--depth", "1",
            "https://github.com/ByteDance-Seed/Depth-Anything-3.git",
            GP_DA3_COMMIT,
        ])
        subprocess.check_call([
            "git", "-C", str(gp_da3_root),
            "checkout", "-q", "--detach", "FETCH_HEAD",
        ])

    gp_source_path = str(gp_da3_root / "src")
    if gp_source_path not in sys.path:
        sys.path.insert(0, gp_source_path)
    return gp_da3_root
