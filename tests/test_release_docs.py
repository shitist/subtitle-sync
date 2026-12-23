import re
import unittest
from pathlib import Path

from backend_manifest import VERSION


class ReleaseDocsTests(unittest.TestCase):
    def test_readme_download_matches_release(self):
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
        filename = f"SubtitleSync-v{VERSION}.exe"
        url = f"https://github.com/shitist/subtitle-sync/releases/download/v{VERSION}/{filename}"
        links = re.findall(r"\[([^\]]*)\]\(([^)]+/releases/download/[^)]+\.exe)\)", readme)
        self.assertEqual([target for _, target in links], [url], "请同步 README 的正式版下载链接")
        self.assertIn(filename, links[0][0])
