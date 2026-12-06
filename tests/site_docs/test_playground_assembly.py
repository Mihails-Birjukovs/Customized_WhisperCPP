from pathlib import Path
import tempfile,unittest,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"scripts"))
from assemble_pages_playground import FILES,RETIRE_WORKER,assemble,inventory

class PlaygroundAssemblyTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory()
  self.addCleanup(self.tmp.cleanup)
  self.root=Path(self.tmp.name)
  self.site=self.root/"site";self.site.mkdir()
  (self.site/"index.html").write_text("Recover from output loops. <a href=\"playground/\">Open transcription playground</a>",encoding="utf-8")
  (self.site/"existing.css").write_text("body{}",encoding="utf-8")
  self.build=self.root/"build";self.build.mkdir()
  for rel in FILES.values():
   p=self.build/rel;p.parent.mkdir(parents=True,exist_ok=True)
   p.write_text('<html><script src="coi-serviceworker.js"></script><body>Fixture</body></html>' if rel=="whisper.wasm/index.html" else "synthetic fixture",encoding="utf-8")
  self.worker=self.root/"coi-serviceworker.js";self.worker.write_text("// fixture worker",encoding="utf-8")
 def test_exact_assets_docs_unchanged(self):
  before=inventory(self.site)
  (self.build/"private.wav").write_bytes(b"fixture")
  r=assemble(self.site,self.build,self.worker)
  self.assertTrue(r["docs_root_unchanged"])
  self.assertEqual(set(r["files_sha256"]),set(FILES)|{"coi-serviceworker.js"})
  self.assertFalse((self.site/"playground/private.wav").exists())
  for k,v in before.items():self.assertEqual(inventory(self.site)[k],v)
  self.assertIn('href="../"',(self.site/"playground/index.html").read_text())
  self.assertEqual((self.site/"playground/coi-serviceworker.js").read_bytes(),self.worker.read_bytes())
  self.assertEqual((self.site/"coi-serviceworker.js").read_text(),RETIRE_WORKER)
  self.assertNotIn("fetch",RETIRE_WORKER)
 def test_collision_rejected(self):
  (self.site/"playground").mkdir()
  with self.assertRaises(ValueError):assemble(self.site,self.build,self.worker)
 def test_missing_asset_rejected_before_copy(self):
  (self.build/"libmain.js").unlink()
  with self.assertRaises(ValueError):assemble(self.site,self.build,self.worker)
  self.assertFalse((self.site/"playground").exists())
 def test_only_one_pages_publisher(self):
  publishers=[p.name for p in (ROOT/".github/workflows").glob("*.yml") if "actions/deploy-pages@" in p.read_text(encoding="utf-8")]
  self.assertEqual(publishers,["stage22-pages.yml"])
  workflow=(ROOT/".github/workflows/stage22-pages.yml").read_text(encoding="utf-8")
  self.assertLess(workflow.index("python scripts/assemble_pages_playground.py"),workflow.index("actions/upload-pages-artifact"))
