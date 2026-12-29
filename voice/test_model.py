import unittest
from server import Engine


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_colab_parity(self):
        for text, label, expected in [
            ('How can I change my PIN?', 'Banking/change_pin', 93.61),
            ('Play some jazz', 'SNIPS/PlayMusic', 76.78),
            ('Set a timer for ten minutes', 'CLINC/timer', 86.02),
        ]:
            with self.subTest(text=text):
                top = self.engine.predict(text)[0]
                self.assertEqual(top['label'], label)
                self.assertAlmostEqual(top['score'], expected, delta=.05)

    def test_silence(self):
        self.assertEqual(self.engine.transcribe(bytes(32000)), '')
