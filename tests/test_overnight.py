import contextlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_overnight as runner
from summarize_overnight import metrics


class OvernightTests(unittest.TestCase):
    def test_timeout_stays_in_the_metric_denominator(self):
        result=metrics([{"ground_truth":"up","status":"valid","prediction":"up"},
                        {"ground_truth":"up","status":"timeout_uncertain"}])
        self.assertEqual(result["n"],2)
        self.assertEqual(result["accuracy"],.5)

    def test_failed_incomplete_and_ambiguous_answers(self):
        def response(text, status):
            return runner.response_record({"status":status, "model":"gpt-5.6-sol",
                                           "output":[{"type":"message","content":[{"type":"output_text","text":text}]}]})
        self.assertEqual(response("<answer>up</answer>", "completed")["prediction"], "up")
        for text,status in [("<answer>up</answer>","incomplete"), ("","completed"),
                            ("<answer>up</answer> <answer>down</answer>","completed")]:
            self.assertIsNone(response(text,status)["prediction"])

    def test_connection_requests_count_toward_hard_cap(self):
        db=sqlite3.connect(":memory:")
        db.executescript("""CREATE TABLE attempt (id INTEGER PRIMARY KEY, arm TEXT, sid TEXT, started REAL, result TEXT);
                            CREATE TABLE terminal (arm TEXT,sid TEXT,result TEXT,PRIMARY KEY (arm,sid));""")
        calls=[]
        bundle={"pilot_sample_ids":["first","second","third"]}
        prompts={arm:{row:"Only prompt" for row in bundle["pilot_sample_ids"]} for arm in runner.ARMS}
        rows=[{"sample_id":sid} for sid in bundle["pilot_sample_ids"]]

        def fake_send(prompt, _key):
            self.assertEqual(prompt, "Only prompt")
            calls.append(prompt)
            return dict(status="valid", fatal=False, retryable=False)

        with tempfile.TemporaryDirectory() as temp:
            with patch.multiple(runner, RUN=Path(temp), LIMIT=6, send=fake_send,
                                configured_key=lambda:"mock-key",
                                single_runner=contextlib.nullcontext,
                                open_run=lambda:(db,bundle,rows,prompts,time.time(),1)):
                with patch.object(sys,"argv",["test","--workers","2"]):
                    self.assertEqual(runner.run(),2)
            final=json.loads((Path(temp)/"progress.json").read_text(encoding="utf-8"))
        self.assertEqual(len(calls),5)
        self.assertEqual(final["requests_reserved"],6)
        self.assertEqual(final["status"],"request_cap")


if __name__=="__main__":
    unittest.main()
