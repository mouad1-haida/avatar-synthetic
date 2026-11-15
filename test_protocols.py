import unittest

from avatar_synthetic.cdss.clinical_protocols import select_protocols


class ProtocolTests(unittest.TestCase):
    def test_selects_static_protocol_without_medication_content(self):
        protocols = select_protocols([
            {"condition": "appendicitis", "probability": 0.71},
            {"condition": "gastroenteritis", "probability": 0.92},
        ])
        self.assertEqual(len(protocols), 1)
        self.assertEqual(protocols[0].condition, "appendicitis")
        self.assertNotIn("dose", " ".join(protocols[0].actions).lower())


if __name__ == "__main__":
    unittest.main()
