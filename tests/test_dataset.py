import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.jul_gpt.data.dataset import iter_documents

class SplitReaderTest(unittest.TestCase):
    def test_pretrain_cannot_contain_reserved_songs(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "jul_split.csv").write_text("genius_id,split,group_id\n1,train,1\n2,validation,2\n3,test,3\n")
            exclusion = p / "pretrain_exclusions.csv"
            exclusion.write_text("genius_id,reason\n2,validation\n3,test\n4,matched_holdout_lyrics\n")
            cache = p / "songs.jsonl"
            cache.write_text("".join(json.dumps([str(i),"artist", "[Couplet]\nTexte"])+"\n"
                                     for i in range(1,6)),encoding="utf-8")
            self.assertEqual(list(iter_documents(cache,p,"train")), [("1","Texte")])
            self.assertEqual(list(iter_documents(cache,p,"pretrain")), [("1","Texte"),("5","Texte")])
            exclusion.write_text("genius_id,reason\n2,validation\n")
            with self.assertRaises(ValueError):
                list(iter_documents(cache,p,"pretrain"))

if __name__ == "__main__":
    unittest.main()
