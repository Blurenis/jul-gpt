import unittest
from src.jul_gpt.data.text import clean_lyrics

class CleanLyricsTest(unittest.TestCase):
    def test_removes_headers_preserves_structure(self):
        text = "\ufeff[Couplet 1 : Test]\r\nJ'avance !  \r\n\r\n\r\n[Refrain]\r\nCafé [ad-lib]\r\nCafé [ad-lib]"
        self.assertEqual(clean_lyrics(text), "J'avance !\n\nCafé [ad-lib]\nCafé [ad-lib]")

    def test_nfc_and_preserves_inline(self):
        self.assertEqual(clean_lyrics("Cafe\u0301 [verse]"), "Café [verse]")

    def test_header_only(self):
        self.assertEqual(clean_lyrics("[Outro]\n"), "")

if __name__ == "__main__":
    unittest.main()
