import csv
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.summarize_corpus import COLUMNS, run

class EDASummaryTest(unittest.TestCase):
    def test_reserved_lyrics_do_not_enter_lexical_report(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            lines = StringIO()
            w = csv.writer(lines)
            w.writerow(COLUMNS)
            for i, artist, marker, tag in [
                (1,"JuL","trainword","rap"),
                (2,"JuL","holdoutword","rap"),
                (3,"JuL","testword","rap"),
                (4,"Autre","outsiderword","rap"),
                (5,"Autre","publicword","rap"),
                (6,"Autre","notrapword","rock"),
            ]:
                w.writerow([i, artist, "Titre", tag, "fr", "fr", "fr", marker])
            archive = p / "test.zip"
            with ZipFile(archive, "w") as f:
                f.writestr("song_lyrics.csv", lines.getvalue())
            (p / "jul_split.csv").write_text("genius_id,split,group_id\n1,train,1\n2,validation,2\n3,test,3\n")
            (p / "pretrain_exclusions.csv").write_text("genius_id,reason\n2,validation\n3,test\n4,matched_holdout_lyrics\n")
            (p / "similarity_matches.csv").write_text("source_id,jul_id,jaccard_5grams\n4,3,0.9\n")
            r = run(archive, p)
            self.assertEqual(r["source_counts"]["eligible_french_rap"], 5)
            self.assertEqual(r["jul_train_text"]["top_words"], [("trainword", 1)])
            self.assertEqual(dict(r["pretrain_text"]["top_words"]), {"trainword":1,"publicword":1})
            self.assertTrue(r["near_pair_metadata_audit"][0]["excluded_cross_artist"])

if __name__ == "__main__":
    unittest.main()
