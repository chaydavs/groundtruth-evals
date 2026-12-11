import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from agents.runner import OllamaModel, parse_json_loose

class TestParseJsonLoose(unittest.TestCase):
    def test_plain(self): self.assertEqual(parse_json_loose('{"a":1}'), {"a":1})
    def test_fenced(self): self.assertEqual(parse_json_loose('```json\n{"a":1}\n```'), {"a":1})
    def test_prose_around(self): self.assertEqual(parse_json_loose('Here: {"lines":[]} done'), {"lines":[]})
    def test_trailing_comma(self): self.assertEqual(parse_json_loose('{"a":1,}'), {"a":1})
    def test_array(self): self.assertEqual(parse_json_loose('x [1,2] y'), [1,2])
    def test_garbage_none(self): self.assertIsNone(parse_json_loose('no json here'))
    def test_nested_braces_in_string(self):
        self.assertEqual(parse_json_loose('{"item":"a {b}","qty":2}'), {"item":"a {b}","qty":2})
    def test_adapter_defaults(self):
        m=OllamaModel(); self.assertEqual(m.model_id,"qwen2.5:1.5b"); self.assertEqual(m.stats["calls"],0)
if __name__=="__main__": unittest.main()
